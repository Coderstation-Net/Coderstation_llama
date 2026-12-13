<?php

declare(strict_types=1);

require_once __DIR__ . '/helpers.php';
require_once __DIR__ . '/LlamaChat.php';

$cfg       = loadAppConfig();
$idleLimit = (int) ($cfg['idle_unload_seconds'] ?? 300);

function normalizeMessages(array $payload, array $cfg, string $activeModel): array
{
    $messages  = [];
    $hasSystem = false;
    foreach (($payload['messages'] ?? []) as $msg) {
        if (!is_array($msg) || !isset($msg['role'], $msg['content'])) {
            continue;
        }
        $role = in_array($msg['role'], ['system', 'user', 'assistant'], true) ? $msg['role'] : 'user';
        if ($role === 'system') {
            $hasSystem = true;
        }
        $messages[] = ['role' => $role, 'content' => (string) $msg['content']];
    }

    $sysPrompt = trim((string) ($payload['system_prompt'] ?? ($cfg['system_prompt'] ?? '')));
    if (!$hasSystem && $sysPrompt !== '') {
        array_unshift($messages, ['role' => 'system', 'content' => $sysPrompt]);
    }

    $fastMode = (bool) ($payload['fast_mode'] ?? ($cfg['fast_mode'] ?? true));
    $isQwen3  = stripos($activeModel, 'qwen3') !== false;
    if ($fastMode && $isQwen3 && !empty($messages)) {
        $lastIdx = count($messages) - 1;
        if ($messages[$lastIdx]['role'] === 'user' && !str_contains($messages[$lastIdx]['content'], '/no_think')) {
            $messages[$lastIdx]['content'] .= ' /no_think';
        }
    }

    return $messages;
}

// Single-instance lock so only one GPU resident worker runs at a time
$instanceLock = @fopen($cfg['lock_file'], 'c+');
if ($instanceLock === false || !flock($instanceLock, LOCK_EX | LOCK_NB)) {
    exit(0);
}

$chat         = null;
$loadedConfig = null;
$activeModel  = $cfg['model'];
$lastActivity = time();

$writeAlive = static function () use ($cfg, &$chat, &$activeModel, &$lastActivity, $idleLimit): void {
    @file_put_contents($cfg['alive_file'], json_encode([
        'pid'            => getmypid(),
        'ts'             => time(),
        'model_loaded'   => $chat !== null,
        'active_model'   => $activeModel,
        'active_backend' => $chat?->getActiveBackend() ?? 'loading',
        'idle_remaining' => max(0, $idleLimit - (time() - $lastActivity)),
    ]));
};

$ensureLoaded = static function (
    string $modelFile,
    string $device,
    string $backend,
    int $gpuLayers,
    int $ctxSize,
    int $threads
) use (&$chat, &$loadedConfig, &$activeModel, $cfg): float {
    $useGpu          = ($device === 'gpu' || $backend === 'cuda' || $backend === 'vulkan');
    $effectiveLayers = $useGpu ? $gpuLayers : 0;
    $want            = [
        'model'      => $modelFile,
        'use_gpu'    => $useGpu,
        'backend'    => $backend,
        'gpu_layers' => $effectiveLayers,
        'ctx_size'   => $ctxSize,
    ];

    if ($chat !== null && $loadedConfig === $want) {
        return 0.0;
    }

    $start = microtime(true);
    $chat  = null;
    gc_collect_cycles();

    $modelPath = $cfg['models_dir'] . DIRECTORY_SEPARATOR . $modelFile;
    $chat      = new LlamaChat(
        modelPath: $modelPath,
        dllDir: $cfg['dll_dir'],
        useGpu: $useGpu,
        gpuLayers: $effectiveLayers,
        ctxSize: $ctxSize,
        threads: $threads,
        temperature: (float) ($cfg['temperature'] ?? 0.7),
        systemPrompt: null,
        backend: $backend
    );
    $loadedConfig = $want;
    $activeModel  = $modelFile;
    return round(microtime(true) - $start, 2);
};

$writeAlive();

while (true) {
    $writeAlive();

    if (is_file($cfg['unload_file'])) {
        @unlink($cfg['unload_file']);
        break;
    }

    if ((time() - $lastActivity) >= $idleLimit) {
        break;
    }

    $reqFiles = glob($cfg['queue_dir'] . DIRECTORY_SEPARATOR . '*.req');
    if (empty($reqFiles)) {
        usleep(50000);
        continue;
    }

    sort($reqFiles, SORT_STRING);
    $reqPath   = $reqFiles[0];
    $base      = $cfg['queue_dir'] . DIRECTORY_SEPARATOR . basename($reqPath, '.req');
    $outPath   = "{$base}.out";
    $donePath  = "{$base}.done";
    $abortPath = "{$base}.abort";

    $payload = json_decode((string) @file_get_contents($reqPath) ?: '{}', true);
    @unlink($reqPath);

    if (!is_array($payload)) {
        @file_put_contents($outPath, formatSse('error', ['message' => 'Invalid request payload.']), FILE_APPEND);
        @file_put_contents($donePath, '1');
        continue;
    }

    $lastActivity = time();

    $modelFile  = resolveModelFile((string) ($payload['model'] ?? ''), $cfg);
    $device     = strtolower((string) ($payload['device'] ?? ($cfg['default_device'] ?? 'gpu')));
    $cfgBackend = strtolower((string) ($cfg['gpu_backend'] ?? 'auto'));
    $backend    = strtolower((string) ($payload['backend'] ?? ($device === 'gpu' ? $cfgBackend : 'cpu')));
    if (!in_array($backend, ['auto', 'cpu', 'cuda', 'vulkan'], true)) {
        $backend = 'auto';
    }
    $gpuLayers = max(0, min(200, (int) ($payload['gpu_layers'] ?? ($cfg['gpu_layers'] ?? 99))));
    $maxTokens = max(1, min(4096, (int) ($payload['max_tokens'] ?? ($cfg['max_tokens'] ?? 928))));
    $ctxSize   = max(512, min(16384, (int) ($payload['ctx_size'] ?? ($cfg['ctx_size'] ?? 2048))));
    $temp      = max(0.0, min(2.0, (float) ($payload['temp'] ?? ($cfg['temperature'] ?? 0.7))));
    $topP      = max(0.0, min(1.0, (float) ($payload['top_p'] ?? ($cfg['top_p'] ?? 0.9))));
    $topK      = max(0, min(200, (int) ($payload['top_k'] ?? ($cfg['top_k'] ?? 40))));
    $threads   = max(0, min(64, (int) ($payload['threads'] ?? ($cfg['threads'] ?? 0))));

    $messages = normalizeMessages($payload, $cfg, $modelFile);
    if (empty($messages)) {
        @file_put_contents($outPath, formatSse('error', ['message' => 'No valid messages provided.']), FILE_APPEND);
        @file_put_contents($donePath, '1');
        continue;
    }

    try {
        $useGpu    = ($device === 'gpu' || $backend === 'cuda' || $backend === 'vulkan');
        $needsLoad = ($chat === null)
            || ($loadedConfig['model'] !== $modelFile)
            || ($loadedConfig['use_gpu'] !== $useGpu)
            || ($loadedConfig['backend'] !== $backend)
            || ($loadedConfig['ctx_size'] !== $ctxSize)
            || ($useGpu && $loadedConfig['gpu_layers'] !== $gpuLayers);

        $loadSec = 0.0;
        if ($needsLoad) {
            $mins = (int) ceil($idleLimit / 60);
            @file_put_contents($outPath, formatSse('status', ['message' => "Loading {$modelFile} into " . strtoupper($device) . " (stays loaded {$mins} min)..."]), FILE_APPEND);
            $loadSec = $ensureLoaded($modelFile, $device, $backend, $gpuLayers, $ctxSize, $threads);
            $writeAlive();
        }

        $chat->updateSampler($temp, $topP, $topK);

        @file_put_contents($outPath, formatSse('meta', [
            'model'          => $modelFile,
            'gpu_supported'  => $chat->isGpuSupported(),
            'using_gpu'      => $chat->isUsingGpu(),
            'active_backend' => $chat->getActiveBackend(),
            'gpu_layers'     => $chat->getGpuLayers(),
            'threads'        => $chat->getThreads(),
            'load_seconds'   => $loadSec,
            'warm'           => $loadSec === 0.0,
        ]), FILE_APPEND);

        @file_put_contents($outPath, formatSse('status', ['message' => 'Generating response...']), FILE_APPEND);

        $genStart   = microtime(true);
        $tokenCount = 0;

        $chat->chatWithHistory(
            $messages,
            $maxTokens,
            static function (string $piece) use ($outPath, &$tokenCount): void {
                $tokenCount++;
                @file_put_contents($outPath, formatSse('token', ['text' => $piece]), FILE_APPEND);
            },
            static function () use ($abortPath, $cfg): bool {
                return is_file($abortPath) || is_file($cfg['unload_file']);
            }
        );

        $elapsed = microtime(true) - $genStart;
        @file_put_contents($outPath, formatSse('done', [
            'tokens'         => $tokenCount,
            'gen_seconds'    => round($elapsed, 2),
            'tokens_per_sec' => $elapsed > 0 ? round($tokenCount / $elapsed, 2) : 0,
        ]), FILE_APPEND);
    } catch (Throwable $e) {
        @file_put_contents($outPath, formatSse('error', ['message' => $e->getMessage()]), FILE_APPEND);
    } finally {
        $lastActivity = time();
        $writeAlive();
        @file_put_contents($donePath, '1');
    }
}

$chat = null;
gc_collect_cycles();
@unlink($cfg['alive_file']);
flock($instanceLock, LOCK_UN);
fclose($instanceLock);
