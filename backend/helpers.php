<?php

declare(strict_types=1);

/**
 * Shared configuration and helper functions for Coderstation backend.
 */

function loadAppConfig(): array
{
    $cfg       = require __DIR__ . '/configuration.php';
    $rootDir   = dirname(__DIR__);
    $modelsDir = $rootDir . DIRECTORY_SEPARATOR . 'models';
    $dllDir    = $rootDir . DIRECTORY_SEPARATOR . 'libraries';
    $modelFile = basename((string) ($cfg['model'] ?? 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'));
    $queueDir  = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'llama_php_queue';

    if (!is_dir($queueDir)) {
        @mkdir($queueDir, 0777, true);
    }

    return array_merge($cfg, [
        'root_dir'    => $rootDir,
        'models_dir'  => $modelsDir,
        'model'       => $modelFile,
        'model_path'  => $modelsDir . DIRECTORY_SEPARATOR . $modelFile,
        'dll_dir'     => $dllDir,
        'queue_dir'   => $queueDir,
        'alive_file'  => $queueDir . DIRECTORY_SEPARATOR . 'engine.alive',
        'unload_file' => $queueDir . DIRECTORY_SEPARATOR . 'engine.unload',
        'lock_file'   => $queueDir . DIRECTORY_SEPARATOR . 'engine.lock',
    ]);
}

/**
 * List available .gguf model files in the models directory.
 *
 * @return string[]
 */
function listAvailableModels(string $modelsDir): array
{
    if (!is_dir($modelsDir)) {
        return [];
    }
    $files = glob($modelsDir . DIRECTORY_SEPARATOR . '*.gguf') ?: [];
    $names = array_map('basename', $files);
    sort($names, SORT_NATURAL | SORT_FLAG_CASE);
    return $names;
}

/**
 * Resolve a requested model filename safely within the models directory.
 */
function resolveModelFile(string $requested, array $cfg): string
{
    $candidate = basename(trim($requested));
    if ($candidate !== '' && str_ends_with(strtolower($candidate), '.gguf')) {
        $fullPath = $cfg['models_dir'] . DIRECTORY_SEPARATOR . $candidate;
        if (is_file($fullPath)) {
            return $candidate;
        }
    }
    return $cfg['model'];
}

function formatSse(string $event, array $data): string
{
    return "event: {$event}\ndata: " . json_encode($data, JSON_UNESCAPED_UNICODE) . "\n\n";
}

function sendSse(string $event, array $data): void
{
    echo formatSse($event, $data);
    if (ob_get_level() > 0) {
        ob_flush();
    }
    flush();
}

function resolvePhpCli(): string
{
    $candidates = [];
    if (is_string(PHP_BINARY) && PHP_BINARY !== '' && stripos(basename(PHP_BINARY), 'php') === 0) {
        $candidates[] = PHP_BINARY;
    }
    $ini = php_ini_loaded_file();
    if (is_string($ini) && $ini !== '') {
        $candidates[] = dirname($ini) . DIRECTORY_SEPARATOR . 'php.exe';
    }
    if (defined('PHP_BINDIR') && PHP_BINDIR !== '') {
        $candidates[] = PHP_BINDIR . DIRECTORY_SEPARATOR . 'php.exe';
    }
    foreach ($candidates as $path) {
        if (is_file($path)) {
            return $path;
        }
    }
    return 'php';
}

function readEngineAlive(string $aliveFile): ?array
{
    if (!is_file($aliveFile)) {
        return null;
    }
    $data = json_decode((string) @file_get_contents($aliveFile), true);
    if (!is_array($data) || !isset($data['ts'])) {
        return null;
    }
    if ((time() - (int) $data['ts']) > 30) {
        return null;
    }
    return $data;
}
