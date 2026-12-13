<?php

declare(strict_types=1);

require_once __DIR__ . '/helpers.php';
require_once __DIR__ . '/LlamaChat.php';

$cfg = loadAppConfig();

function ensureWorkerRunning(array $cfg): bool
{
    if (readEngineAlive($cfg['alive_file']) !== null) {
        return true;
    }

    $phpCli = resolvePhpCli();
    $worker = __DIR__ . DIRECTORY_SEPARATOR . 'infer.php';

    if (stripos(PHP_OS_FAMILY, 'Windows') !== false) {
        $args = [];
        if (!extension_loaded('ffi')) {
            $args[] = "'-d'";
            $args[] = "'extension=ffi'";
        }
        $args[] = "'-d'";
        $args[] = "'ffi.enable=true'";
        $args[] = "'" . str_replace("'", "''", $worker) . "'";

        $psCmd = sprintf(
            'powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath \'%s\' -ArgumentList %s -WorkingDirectory \'%s\' -WindowStyle Hidden"',
            str_replace("'", "''", $phpCli),
            implode(',', $args),
            str_replace("'", "''", __DIR__)
        );
        @pclose(@popen($psCmd, 'r'));
    } else {
        $ffiFlag = extension_loaded('ffi') ? '' : ' -d extension=ffi';
        @exec(escapeshellarg($phpCli) . $ffiFlag . ' -d ffi.enable=true ' . escapeshellarg($worker) . ' > /dev/null 2>&1 &');
    }

    $deadline = microtime(true) + 4.0;
    while (microtime(true) < $deadline) {
        usleep(150000);
        if (readEngineAlive($cfg['alive_file']) !== null) {
            return true;
        }
    }
    return false;
}

$action = $_GET['action'] ?? '';

// Unload model from GPU/CPU memory
if ($action === 'unload') {
    header('Content-Type: application/json; charset=utf-8');
    $alive = readEngineAlive($cfg['alive_file']);

    if ($alive !== null) {
        @file_put_contents($cfg['unload_file'], '1');
        $deadline = microtime(true) + 3.0;
        while (microtime(true) < $deadline) {
            usleep(100000);
            if (!is_file($cfg['alive_file'])) {
                break;
            }
        }
        if (is_file($cfg['alive_file']) && !empty($alive['pid']) && stripos(PHP_OS_FAMILY, 'Windows') !== false) {
            $pid = (int) $alive['pid'];
            if ($pid > 0) {
                @exec("taskkill /F /PID {$pid} > NUL 2>&1");
            }
            @unlink($cfg['alive_file']);
        }
        @unlink($cfg['unload_file']);
    }

    echo json_encode(['ok' => true, 'message' => 'Model unloaded from GPU/CPU memory.']);
    exit;
}

// Status endpoint
if ($_SERVER['REQUEST_METHOD'] === 'GET' && $action === 'status') {
    header('Content-Type: application/json; charset=utf-8');

    $dllsExist       = is_file($cfg['dll_dir'] . '/llama.dll') && is_file($cfg['dll_dir'] . '/ggml.dll');
    $modelExists     = is_file($cfg['model_path']);
    $availableModels = listAvailableModels($cfg['models_dir']);
    $backends        = LlamaChat::detectBackendDlls($cfg['dll_dir']);
    $alive           = readEngineAlive($cfg['alive_file']);

    echo json_encode([
        'daemon_running'   => $alive !== null,
        'ffi_enabled'      => true,
        'dlls_exist'       => $dllsExist,
        'model_exists'     => $modelExists,
        'model_name'       => $alive['active_model'] ?? $cfg['model'],
        'default_model'    => $cfg['model'],
        'available_models' => $availableModels,
        'model_loaded'     => $alive !== null ? (bool) ($alive['model_loaded'] ?? false) : false,
        'active_backend'   => $alive['active_backend'] ?? ($backends['vulkan'] ? 'vulkan' : 'cpu'),
        'idle_remaining'   => $alive !== null ? (int) ($alive['idle_remaining'] ?? 0) : 0,
        'gpu_supported'    => $backends['cuda'] || $backends['vulkan'],
        'backends'         => $backends,
        'defaults'         => [
            'device'                  => (string) ($cfg['default_device'] ?? 'gpu'),
            'temperature'             => (float) ($cfg['temperature'] ?? 0.7),
            'max_tokens'              => (int) ($cfg['max_tokens'] ?? 928),
            'system_prompt'           => (string) ($cfg['system_prompt'] ?? 'You are a helpful, concise assistant.'),
            'status_poll_interval_ms' => max(1000, (int) ($cfg['status_poll_interval_ms'] ?? 3000)),
        ],
        'error'            => null,
    ]);
    exit;
}

if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    http_response_code(405);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode(['error' => 'Method not allowed']);
    exit;
}

set_time_limit(0);
ignore_user_abort(false);

header('Content-Type: text/event-stream; charset=utf-8');
header('Cache-Control: no-cache');
header('Connection: keep-alive');
header('X-Accel-Buffering: no');

while (ob_get_level() > 0) {
    ob_end_flush();
}
ob_implicit_flush(true);

$payload = json_decode(file_get_contents('php://input') ?: '{}', true);
if (!is_array($payload) || empty($payload['messages'])) {
    sendSse('error', ['message' => 'Invalid request: messages array is required.']);
    exit;
}

if (!ensureWorkerRunning($cfg)) {
    sendSse('error', ['message' => 'Failed to start PHP GPU inference worker.']);
    exit;
}

$jobId     = sprintf('%014.3f_%s', microtime(true), bin2hex(random_bytes(4)));
$base      = $cfg['queue_dir'] . DIRECTORY_SEPARATOR . $jobId;
$reqPath   = "{$base}.req";
$outPath   = "{$base}.out";
$donePath  = "{$base}.done";
$abortPath = "{$base}.abort";

@file_put_contents($outPath, '');
@file_put_contents($reqPath, json_encode($payload, JSON_UNESCAPED_UNICODE));

$offset    = 0;
$waitStart = microtime(true);

$flushNewBytes = static function (string $path, int &$offset): void {
    clearstatcache(true, $path);
    $size = is_file($path) ? filesize($path) : 0;
    if ($size !== false && $size > $offset) {
        $fh = @fopen($path, 'rb');
        if ($fh !== false) {
            fseek($fh, $offset);
            $chunk = fread($fh, $size - $offset);
            fclose($fh);
            if ($chunk !== false && $chunk !== '') {
                $offset += strlen($chunk);
                echo $chunk;
                if (ob_get_level() > 0) {
                    ob_flush();
                }
                flush();
            }
        }
    }
};

while (true) {
    if (connection_aborted()) {
        @file_put_contents($abortPath, '1');
        break;
    }

    $flushNewBytes($outPath, $offset);

    if (is_file($donePath)) {
        $flushNewBytes($outPath, $offset);
        break;
    }

    $timeoutSec = max(30, min(3600, (int) ($cfg['request_timeout_seconds'] ?? 300)));
    if ((microtime(true) - $waitStart) > $timeoutSec) {
        @file_put_contents($abortPath, '1');
        sendSse('error', ['message' => 'Generation timed out.']);
        break;
    }

    usleep(30000);
}

@unlink($outPath);
@unlink($donePath);
@unlink($abortPath);
