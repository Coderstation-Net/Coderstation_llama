<?php

declare(strict_types=1);

/**
 * Coderstation Application Configuration
 *
 * All default settings are defined here with their valid ranges or options.
 */
return [
    // Model filename located in the `models/` directory (options: any *.gguf file in models/)
    'model'                   => 'Llama-3.2-3B-Instruct-Q4_K_M.gguf',

    // Default compute device selected in the UI (options: 'gpu', 'cpu')
    'default_device'          => 'gpu',

    // GPU backend preference (options: 'auto', 'cuda', 'vulkan', 'cpu')
    'gpu_backend'             => 'auto',

    // Number of layers to offload to GPU (range: 0 to 200; 0 = CPU only, 99 = offload all)
    'gpu_layers'              => 99,

    // Skip <think> reasoning block on Qwen3 models (options: true, false)
    'fast_mode'               => true,

    // Maximum tokens generated per response (range: 1 to 4096)
    'max_tokens'              => 928,

    // Sampling temperature / randomness (range: 0.0 to 2.0; lower = focused, higher = creative)
    'temperature'             => 0.7,

    // Nucleus sampling probability threshold (range: 0.0 to 1.0)
    'top_p'                   => 0.9,

    // Top-K sampling token pool size (range: 0 to 200; 0 = disabled)
    'top_k'                   => 40,

    // Context window size in tokens (range: 512 to 16384)
    'ctx_size'                => 2048,

    // CPU threads used for inference (range: 0 to 64; 0 = auto-detect)
    'threads'                 => 0,

    // Default system prompt sent at the start of conversations (options: any string, '' = none)
    'system_prompt'           => 'You are a helpful, concise assistant.',

    // Idle seconds before automatically unloading model from GPU/CPU memory (range: 30 to 86400)
    'idle_unload_seconds'     => 300,

    // Maximum seconds to wait for a single generation request before timing out (range: 30 to 3600)
    'request_timeout_seconds' => 300,

    // Frontend status polling interval in milliseconds (range: 1000 to 60000)
    'status_poll_interval_ms' => 3000,
];
