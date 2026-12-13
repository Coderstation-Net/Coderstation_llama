<?php

declare(strict_types=1);

class LlamaChat
{
    private FFI $ggml;
    private FFI $llama;
    private ?FFI\CData $model = null;
    private ?FFI\CData $ctx = null;
    private ?FFI\CData $vocab = null;
    private ?FFI\CData $sampler = null;

    private bool $gpuSupported = false;
    private bool $usingGpu = false;
    private int $gpuLayers = 0;
    private int $ctxSize;
    private int $threads;
    private string $activeBackend = 'cpu';
    /** @var string[] */
    private array $loadedBackends = [];

    /** @var array<int, array{role: string, content: string}> */
    private array $history = [];

    /**
     * Inspect which ggml backend DLLs exist in the given directory.
     *
     * @return array{cpu: bool, cuda: bool, vulkan: bool}
     */
    public static function detectBackendDlls(string $dllDir = ''): array
    {
        if ($dllDir === '') {
            $dllDir = dirname(__DIR__) . '/libraries';
        }
        $dir = rtrim(str_replace('\\', '/', $dllDir), '/');
        return [
            'cpu'    => is_file("{$dir}/ggml-cpu.dll"),
            'cuda'   => is_file("{$dir}/ggml-cuda.dll"),
            'vulkan' => is_file("{$dir}/ggml-vulkan.dll"),
        ];
    }

    public function __construct(
        string $modelPath,
        string $dllDir = '',
        bool $useGpu = false,
        int $gpuLayers = 99,
        int $ctxSize = 4096,
        int $threads = 0,
        float $temperature = 0.7,
        float $topP = 0.9,
        int $topK = 40,
        ?string $systemPrompt = 'You are a helpful, concise assistant.',
        string $backend = 'auto'
    ) {
        if (!extension_loaded('ffi')) {
            throw new RuntimeException(
                "PHP FFI extension is not loaded. Run with: php -d extension=ffi -d ffi.enable=true chat.php"
            );
        }

        if ($dllDir === '') {
            $dllDir = dirname(__DIR__) . '/libraries';
        }
        $dllDir = rtrim(str_replace('\\', '/', $dllDir), '/');
        $modelPath = str_replace('\\', '/', $modelPath);
        $backend = strtolower(trim($backend));

        if (!is_file($modelPath)) {
            throw new RuntimeException("Model file not found: {$modelPath}");
        }

        $ggmlDll = "{$dllDir}/ggml.dll";
        $llamaDll = "{$dllDir}/llama.dll";

        if (!is_file($ggmlDll) || !is_file($llamaDll)) {
            throw new RuntimeException("Required DLLs (ggml.dll, llama.dll) not found in: {$dllDir}");
        }

        // Ensure Windows can resolve dependent DLLs (ggml-base.dll, ggml-cpu.dll, ggml-cuda.dll, ggml-vulkan.dll, etc.)
        $currentPath = getenv('PATH') ?: '';
        if (stripos($currentPath, $dllDir) === false) {
            putenv("PATH={$dllDir};{$currentPath}");
        }

        $this->ctxSize = $ctxSize;
        $this->threads = $threads > 0 ? $threads : $this->detectCpuThreads();

        // 1. Load all ggml backends from libraries/ (optimal CPU backend + Vulkan/CUDA)
        $this->ggml = FFI::cdef('
            void * ggml_backend_load(const char * path);
            void ggml_backend_load_all(void);
            void ggml_backend_load_all_from_path(const char * dir_path);
        ', $ggmlDll);

        $available = self::detectBackendDlls($dllDir);
        $this->ggml->ggml_backend_load_all_from_path($dllDir);

        if ($available['cpu']) {
            $this->loadedBackends[] = 'cpu';
        }
        if ($available['vulkan']) {
            $this->loadedBackends[] = 'vulkan';
        }
        if ($available['cuda']) {
            $this->loadedBackends[] = 'cuda';
        }

        // 2. Bind llama.dll C API
        $this->llama = FFI::cdef($this->getCDef(), $llamaDll);
        $this->llama->llama_backend_init();

        $this->gpuSupported = (bool) $this->llama->llama_supports_gpu_offload();

        // 3. Configure model parameters (CPU vs GPU)
        $modelParams = $this->llama->llama_model_default_params();
        if (($useGpu || $backend === 'cuda' || $backend === 'vulkan') && $this->gpuSupported) {
            $modelParams->n_gpu_layers = $gpuLayers;
            $this->usingGpu = true;
            $this->gpuLayers = $gpuLayers;
            if (in_array('cuda', $this->loadedBackends, true)) {
                $this->activeBackend = 'cuda';
            } elseif (in_array('vulkan', $this->loadedBackends, true)) {
                $this->activeBackend = 'vulkan';
            } else {
                $this->activeBackend = 'gpu';
            }
        } else {
            $modelParams->n_gpu_layers = 0;
            $this->usingGpu = false;
            $this->gpuLayers = 0;
            $this->activeBackend = 'cpu';
        }

        // 4. Load GGUF model
        $this->model = $this->llama->llama_model_load_from_file($modelPath, $modelParams);
        if ($this->model === null) {
            throw new RuntimeException("Failed to load model: {$modelPath}");
        }

        $this->vocab = $this->llama->llama_model_get_vocab($this->model);

        // 5. Create inference context
        $ctxParams = $this->llama->llama_context_default_params();
        $ctxParams->n_ctx = $this->ctxSize;
        $ctxParams->n_batch = min(512, $this->ctxSize);
        $ctxParams->n_threads = $this->threads;
        $ctxParams->n_threads_batch = $this->threads;

        $this->ctx = $this->llama->llama_init_from_model($this->model, $ctxParams);
        if ($this->ctx === null) {
            throw new RuntimeException("Failed to initialize llama context.");
        }

        // 6. Initialize sampler chain
        $chainParams = $this->llama->llama_sampler_chain_default_params();
        $this->sampler = $this->llama->llama_sampler_chain_init($chainParams);
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_top_k($topK));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_top_p($topP, 1));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_temp($temperature));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_dist(random_int(0, 0x7FFFFFFF)));

        if ($systemPrompt !== null && $systemPrompt !== '') {
            $this->history[] = ['role' => 'system', 'content' => $systemPrompt];
        }
    }

    public function __destruct()
    {
        if (isset($this->llama)) {
            if ($this->sampler !== null) {
                $this->llama->llama_sampler_free($this->sampler);
                $this->sampler = null;
            }
            if ($this->ctx !== null) {
                $this->llama->llama_free($this->ctx);
                $this->ctx = null;
            }
            if ($this->model !== null) {
                $this->llama->llama_model_free($this->model);
                $this->model = null;
            }
            $this->llama->llama_backend_free();
        }
    }

    public function isGpuSupported(): bool
    {
        return $this->gpuSupported;
    }

    public function isUsingGpu(): bool
    {
        return $this->usingGpu;
    }

    public function getGpuLayers(): int
    {
        return $this->gpuLayers;
    }

    public function getThreads(): int
    {
        return $this->threads;
    }

    public function getActiveBackend(): string
    {
        return $this->activeBackend;
    }

    /** @return string[] */
    public function getLoadedBackends(): array
    {
        return $this->loadedBackends;
    }

    public function clearHistory(?string $systemPrompt = 'You are a helpful, concise assistant.'): void
    {
        $this->history = [];
        if ($systemPrompt !== null && $systemPrompt !== '') {
            $this->history[] = ['role' => 'system', 'content' => $systemPrompt];
        }
    }

    /**
     * Send a user message and stream the assistant's reply.
     *
     * @param callable(string): void|null $onToken Called for each generated text piece.
     */
    public function chat(string $userMessage, int $maxTokens = 512, ?callable $onToken = null): string
    {
        $this->history[] = ['role' => 'user', 'content' => $userMessage];
        $response = $this->chatWithHistory($this->history, $maxTokens, $onToken);
        $this->history[] = ['role' => 'assistant', 'content' => $response];
        return $response;
    }

    /**
     * Generate a reply from an explicit list of chat messages.
     *
     * @param array<int, array{role: string, content: string}> $messages
     * @param callable(string): void|null $onToken Called for each generated text piece.
     * @param callable(): bool|null $shouldStop Optional callback returning true to abort generation.
     */
    public function chatWithHistory(
        array $messages,
        int $maxTokens = 512,
        ?callable $onToken = null,
        ?callable $shouldStop = null
    ): string {
        $prompt = $this->formatChatPrompt($messages);

        // Instant KV cache clear (no context reallocation!)
        $this->resetContext();

        $tokens = $this->tokenize($prompt, true, true);
        if (empty($tokens)) {
            throw new RuntimeException("Tokenization returned 0 tokens.");
        }

        // Feed prompt tokens in chunks of n_batch
        $batchSize = min(512, $this->ctxSize);
        $totalPromptTokens = count($tokens);
        for ($offset = 0; $offset < $totalPromptTokens; $offset += $batchSize) {
            if ($shouldStop !== null && $shouldStop()) {
                return '';
            }
            $chunk = array_slice($tokens, $offset, $batchSize);
            $n = count($chunk);
            $cTokens = $this->llama->new("int32_t[{$n}]");
            for ($i = 0; $i < $n; $i++) {
                $cTokens[$i] = $chunk[$i];
            }
            $batch = $this->llama->llama_batch_get_one($cTokens, $n);
            $rc = $this->llama->llama_decode($this->ctx, $batch);
            if ($rc !== 0) {
                throw new RuntimeException("llama_decode failed during prompt evaluation (code {$rc}).");
            }
        }

        // Generate response tokens
        $response = '';
        $nextTokenBuf = $this->llama->new('int32_t[1]');

        for ($i = 0; $i < $maxTokens; $i++) {
            if ($shouldStop !== null && $shouldStop()) {
                break;
            }

            $tokenId = $this->llama->llama_sampler_sample($this->sampler, $this->ctx, -1);

            if ($this->llama->llama_vocab_is_eog($this->vocab, $tokenId)) {
                break;
            }

            $piece = $this->tokenToPiece($tokenId);
            $response .= $piece;
            if ($onToken !== null && $piece !== '') {
                $onToken($piece);
            }

            $nextTokenBuf[0] = $tokenId;
            $batch = $this->llama->llama_batch_get_one($nextTokenBuf, 1);
            $rc = $this->llama->llama_decode($this->ctx, $batch);
            if ($rc !== 0) {
                break;
            }
        }

        return $response;
    }

    public function updateSampler(float $temperature = 0.7, float $topP = 0.9, int $topK = 40): void
    {
        if ($this->sampler !== null) {
            $this->llama->llama_sampler_free($this->sampler);
            $this->sampler = null;
        }
        $chainParams = $this->llama->llama_sampler_chain_default_params();
        $this->sampler = $this->llama->llama_sampler_chain_init($chainParams);
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_top_k($topK));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_top_p($topP, 1));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_temp($temperature));
        $this->llama->llama_sampler_chain_add($this->sampler, $this->llama->llama_sampler_init_dist(random_int(0, 0x7FFFFFFF)));
    }

    private function resetContext(): void
    {
        $mem = $this->llama->llama_get_memory($this->ctx);
        if ($mem !== null) {
            $this->llama->llama_memory_clear($mem, false);
        }
        $this->llama->llama_sampler_reset($this->sampler);
    }

    /**
     * @param array<int, array{role: string, content: string}> $messages
     */
    private function formatChatPrompt(array $messages): string
    {
        $tmpl = $this->llama->llama_model_chat_template($this->model, null);
        $count = count($messages);

        $cMsgs = $this->llama->new("struct llama_chat_message[{$count}]");
        // Keep C strings alive until llama_chat_apply_template finishes
        $cStrings = [];

        foreach ($messages as $idx => $msg) {
            $roleStr = $this->makeCString($msg['role']);
            $contentStr = $this->makeCString($msg['content']);
            $cStrings[] = $roleStr;
            $cStrings[] = $contentStr;
            $cMsgs[$idx]->role = $roleStr;
            $cMsgs[$idx]->content = $contentStr;
        }

        $needed = $this->llama->llama_chat_apply_template($tmpl, $cMsgs, $count, true, null, 0);
        if ($needed < 0) {
            // Fallback to ChatML (Qwen3 native format)
            $out = '';
            foreach ($messages as $msg) {
                $out .= "<|im_start|>{$msg['role']}\n{$msg['content']}<|im_end|>\n";
            }
            return $out . "<|im_start|>assistant\n";
        }

        $bufSize = $needed + 1;
        $buf = $this->llama->new("char[{$bufSize}]");
        $written = $this->llama->llama_chat_apply_template($tmpl, $cMsgs, $count, true, $buf, $bufSize);

        return FFI::string($buf, max(0, $written));
    }

    /**
     * @return int[]
     */
    private function tokenize(string $text, bool $addSpecial, bool $parseSpecial): array
    {
        $len = strlen($text);
        $maxTokens = $len + 32;
        $buf = $this->llama->new("int32_t[{$maxTokens}]");

        $n = $this->llama->llama_tokenize($this->vocab, $text, $len, $buf, $maxTokens, $addSpecial, $parseSpecial);
        if ($n < 0) {
            $maxTokens = -$n + 8;
            $buf = $this->llama->new("int32_t[{$maxTokens}]");
            $n = $this->llama->llama_tokenize($this->vocab, $text, $len, $buf, $maxTokens, $addSpecial, $parseSpecial);
        }

        $tokens = [];
        for ($i = 0; $i < $n; $i++) {
            $tokens[] = (int) $buf[$i];
        }
        return $tokens;
    }

    private function tokenToPiece(int $tokenId): string
    {
        $buf = $this->llama->new('char[256]');
        $n = $this->llama->llama_token_to_piece($this->vocab, $tokenId, $buf, 256, 0, true);
        if ($n < 0) {
            $size = -$n + 1;
            $buf = $this->llama->new("char[{$size}]");
            $n = $this->llama->llama_token_to_piece($this->vocab, $tokenId, $buf, $size, 0, true);
        }
        if ($n <= 0) {
            return '';
        }
        return FFI::string($buf, $n);
    }

    private function makeCString(string $str): FFI\CData
    {
        $len = strlen($str);
        $cStr = $this->llama->new('char[' . ($len + 1) . ']', false);
        if ($len > 0) {
            FFI::memcpy($cStr, $str, $len);
        }
        $cStr[$len] = "\0";
        return $cStr;
    }

    private function detectCpuThreads(): int
    {
        $env = getenv('NUMBER_OF_PROCESSORS');
        if ($env !== false && is_numeric($env)) {
            return max(1, (int) floor((int) $env / 2));
        }
        return 4;
    }

    private function getCDef(): string
    {
        return <<<'CDEF'
typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;

struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_sampler;

struct llama_model_params {
    void * devices;
    const void * tensor_buft_overrides;
    int32_t n_gpu_layers;
    int32_t split_mode;
    int32_t main_gpu;
    const float * tensor_split;
    void * progress_callback;
    void * progress_callback_user_data;
    const void * kv_overrides;
    bool vocab_only;
    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
    uint8_t _pad[64];
};

struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;
    int32_t  n_threads_batch;
    int32_t  rope_scaling_type;
    int32_t  pooling_type;
    int32_t  attention_type;
    int32_t  flash_attn_type;
    float    rope_freq_base;
    float    rope_freq_scale;
    float    yarn_ext_factor;
    float    yarn_attn_factor;
    float    yarn_beta_fast;
    float    yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float    defrag_thold;
    void *   cb_eval;
    void *   cb_eval_user_data;
    int32_t  type_k;
    int32_t  type_v;
    void *   abort_callback;
    void *   abort_callback_data;
    bool     embeddings;
    bool     offload_kqv;
    bool     no_perf;
    bool     op_offload;
    bool     swa_full;
    bool     kv_unified;
    void *   samplers;
    size_t   n_samplers;
    uint8_t  _pad[64];
};

struct llama_batch {
    int32_t n_tokens;
    llama_token  * token;
    float        * embd;
    llama_pos    * pos;
    int32_t      * n_seq_id;
    llama_seq_id ** seq_id;
    int8_t       * logits;
};

struct llama_chat_message {
    const char * role;
    const char * content;
};

struct llama_sampler_chain_params {
    bool no_perf;
    uint8_t _pad[16];
};

void llama_backend_init(void);
void llama_backend_free(void);
bool llama_supports_gpu_offload(void);

struct llama_model_params llama_model_default_params(void);
struct llama_context_params llama_context_default_params(void);

struct llama_model * llama_model_load_from_file(const char * path_model, struct llama_model_params params);
void llama_model_free(struct llama_model * model);
const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
const char * llama_model_chat_template(const struct llama_model * model, const char * name);

struct llama_context * llama_init_from_model(struct llama_model * model, struct llama_context_params params);
void llama_free(struct llama_context * ctx);

void * llama_get_memory(const struct llama_context * ctx);
void llama_memory_clear(void * mem, bool data);

int32_t llama_tokenize(
    const struct llama_vocab * vocab,
    const char * text,
    int32_t text_len,
    llama_token * tokens,
    int32_t n_tokens_max,
    bool add_special,
    bool parse_special);

int32_t llama_token_to_piece(
    const struct llama_vocab * vocab,
    llama_token token,
    char * buf,
    int32_t length,
    int32_t lstrip,
    bool special);

bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);

struct llama_batch llama_batch_get_one(llama_token * tokens, int32_t n_tokens);
int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch);

int32_t llama_chat_apply_template(
    const char * tmpl,
    const struct llama_chat_message * chat,
    size_t n_msg,
    bool add_ass,
    char * buf,
    int32_t length);

struct llama_sampler_chain_params llama_sampler_chain_default_params(void);
struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params);
void llama_sampler_chain_add(struct llama_sampler * chain, struct llama_sampler * smpl);
void llama_sampler_reset(struct llama_sampler * smpl);
void llama_sampler_free(struct llama_sampler * smpl);

struct llama_sampler * llama_sampler_init_top_k(int32_t k);
struct llama_sampler * llama_sampler_init_top_p(float p, size_t min_keep);
struct llama_sampler * llama_sampler_init_temp(float t);
struct llama_sampler * llama_sampler_init_dist(uint32_t seed);
llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);
CDEF;
    }
}
