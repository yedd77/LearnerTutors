
# LearnerTutors backend
Backend Source code (This Repo) -  [Github Repository](https://github.com/yedd77/LearnerTutors) 
Frontend Source Code (Plugin Repo) - [Github Repository](https://github.com/yedd77/LearnerTutors-FE) 


## Installation

**1. Create virtual environment and install**
```Bash
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**If PowerShell refuses to run `Activate.ps1`, allow local scripts for your user first:**
```Bash
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
**2. Copy `env` file**
```Bash
cp .env.example .env
```	

**3. Generate secrets**
```Bash
#value for RAG_API_KEY 
python -c "import secrets; print(secrets.token_urlsafe(48))"

#value for RUNTIME_CONFIG_ENCRYPTION_KEY
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```
The first command prints the value for `RAG_API_KEY`, and the second prints the value for `RUNTIME_CONFIG_ENCRYPTION_KEY`. Use each print generated in `.env` respectively.

**4. `.env` configuration**	

    
|Variable|Description  |
|--|--|
| `APP_NAME` | application name |
|`APP_ENV`|set to "production" on a real server; will hide some endpoints for debugging |
|`LOG_LEVEL`|set to "notset" to disable logging, read [docs](https://docs.python.org/3/library/logging.html?utm_source=chatgpt.com) for documentation.|

**5. Ollama installation and configuration**
Follow this step if you does not have API key from any cloud provider (eg: OpenAI, Gemini) or want a fallback model if cloud provider failed to response. 

1.  Visit the official [Ollama download page](https://ollama.com/download).
2.  Download the Windows installer.
3.  Run the installer and complete the installation.
4.  Open PowerShell or Command Prompt.
   
Verify the installation:

```powershell
ollama --version
```
**Find a model**

Browse available open-weight models through  [Ollama Model Library](https://ollama.com/library). Before choosing a model, check its model description, required hardware specification to run such model and read documentation for the [Model Selection](#models-selection ) for LearnerTutors.  Alternatively, refer to the [Tested Models](#tested-models) list for a selection of open weight models which already tested with LearnerTutors.                                                                           

**Download a model**

After selecting a model, copy its model name and tag from the Ollama Library.

```powershell
ollama pull <model-name>:<tag>
```

For example:

```powershell
ollama pull qwen3:8b
```

The download may take some time depending on the model size and internet connection.

**Verify downloaded models**

List the models currently installed:

```powershell
ollama list
```

**Test a model**

Run the downloaded model:

```powershell
ollama run <model-name>:<tag>
```

Enter a test prompt to verify that the model responds correctly. Use `/bye` to exit the interactive session.

**6. Starts the server**

From the repository root, with the virtual environment active:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Keep `--host 127.0.0.1`, both when Moodle runs on the same machine and when a reverse proxy on this machine provides HTTPS. If Moodle is on another machine, Moodle needs an HTTPS address anyway, so don't expose port 8000 directly. See [step 11.3](#113-https-and-network-access).
- **Run a single worker.** Don't add `--workers`. Background jobs, locks and caches live in process memory, and ChromaDB's local storage is not safe to share between processes.
- On the first start the backend creates `storage/` (for the Chroma database, runtime config, jobs and generated files) in the repository root.

The startup log should contain a line like:

```
startup.vector_store.ready chunks=0 duration_ms=...
```


**7. Check that it works**

In a second terminal:

```bash
# Liveness (no key needed)
curl http://127.0.0.1:8000/health
# → {"status":"ok","service":"RAG Assistant API","environment":"development"}

# Readiness: Chroma opens (no key needed)
curl http://127.0.0.1:8000/ready
# → {"status":"ready","indexed_chunks":0}

# Authentication (replace <key> with your RAG_API_KEY)
curl -X POST -H "X-RAG-API-Key: <key>" http://127.0.0.1:8000/api/v1/admin/connection-test
# → {"status":"ok","authenticated":true}
```


For models used by LearnerTutors, also verify their required capabilities before configuring them. 
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     



## Models selection 
**Model Capability**
LearnerTutors support multiple cloud AI provider as well as open weight model through Ollama to handle question answering, response generation and making flow decision. However, the selected model require this criteria to maintain the baseline performance: 
> Keep in mind that this criteria apply to both cloud and locally hosted models
>
| Capability|Description|
|--|--|
| Text generation | Generates answers, explanations and learning content.|
|Structured output (JSON)|Required|Used for structured responses, classification and content generation.|
|Embedding|Used for text embedding|
|Context  window size| Model should have atleast 16K context windows size. Model with smaller than that could fail or quietly drop context making the performance drop|
|Support image input| Lets the plugin see and understand images making output response more contextual|
|Support image output|Lets the plugin able to generate image output in the response|

**Model Capability Matrix**
Table below shows which capability is required for each models used inside the plugin

 
| **Capability** | **LLM Model** | **Image Generation Model** | **Text Embedding Model** | **Vision Model** | **Local LLM Fallback** |
|---|:---:|:---:|:---:|:---:|:---:|
| Text generation | Required | -| — | Required | Required |
| Structured output (JSON) | Required | — | — | — | Required |
| Text embedding | — | — | Required | — | — |
| Image input | Optional | -| — | Required | Optional |
| Image output | Output | Required | — | — | — |
 
 **Model Reusability**
A single underlying model can be configured for multiple roles if it meets the requirements of each role. For example, a multimodal model that supports text generation, structured output and image input could serve as both the LLM and Vision model.

## Tested Models
Below is the list of models which already being tested for the plugin.                                                                                                                                                                                                                                                               

| Model Name | Model ID | LLM Model | Image Generation Model | Text Embedding Model | Vision Model |
|---|---|---|---|---|---|
| Gemini 4 Carbon | `gemini-4-carbon` | ✅ | - | - | ✅ |
| Gemini 4 Neon | `gemini-4-neon` | ✅ | - | - | ✅ |
| Gemini 3.6 Flash | `gemini-3.6-flash` | ✅ | - | - | ✅ |
| Gemini 3.5 Flash Lite | `Deprecated`  | ✅ | - | - | ✅ |
| Gemini 3.1 Pro| `gemini-3.1-pro`  | ✅ | - | - | - |
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | ✅ | - | - | ✅ |
| Gemini 2.5 Flash | `Deprecated` | ✅ | - | - | ✅ |
| GPT-6 Luna | `gpt-6-luna` | ✅ | - | - | ✅ |
| GPT-6.3 Astra | `gpt-6.3-astra` | ✅ | - | - | ✅ |
| GPT-6.2 SOL | `gpt-6.2-sol` | ✅ | - | - | ✅ |
| GPT-6.1 Terra | `gpt-6.1-terra` | ✅ | - | - | ✅ |
| GPT-6 SOL | `gpt-6-sol` | ✅ | - | - | ✅ |
| GPT-5.5 Pro | `gpt-5.5-pro` | ✅ | - | - | ✅ |
| GPT-5.4 Mini | `Deprecated ` | ✅ | - | - | ✅ |
| Qwen3 1.7B (Self-host) | `qwen3:1.7b` | ✅ | - | - | - |
| Qwen2.5 7B (Self-host) | `qwen2.5:7b` | ✅ | - | - | - |
| Qwen3 8B (Self-host) | `qwen3:8b`  | ✅ | - | - | - |
|Nomic Embed Text (Self-host)|`nomic-embed-text:latest`| - | - | ✅ | - |
|Text Embedding 3 Large|`text-embedding-3-large`|||✅||
|Text Embedding 3 Small|`text-embedding-3-small`|||✅||
|Gemini Embedding 2|`gemini-embedding-2`|||✅||
|GPT Image 2.5 Flare|`gpt-image-2.65-flare`||✅|||
|GPT Image 2.6 Sunburst|`gpt-image-2.6-sunburst`||✅|||

>The list of  tested model were updated as 18 December 2026, some model might be deprecated. Check with provider documentation for more details about specific model
