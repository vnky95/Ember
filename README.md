# Ember

**Ember is a local CPU inference CLI for Windows.** Point it at a compatible GGUF model to chat, generate text from a prompt file, or inspect the model. Once you have the executable and model, inference runs locally; Ember does not upload prompts or download model weights.

```powershell
ember "C:\path to your model.gguf"
```

The quoted path can contain spaces. Add `--fast` to use Ember's fast CPU preset.

## What Ember does

- Runs interactive conversations with saved, resumable sessions.
- Generates text from a UTF-8 prompt file.
- Reads GGUF metadata and tensor layouts, and tokenizes text files.
- Provides CPU diagnostics and advanced kernel tools for development.
- Runs on CPU; the current release does not use a GPU.

Ember implements **compatible Qwen2 text GGUF layouts** and the **Qwen3.5 4B text layout**. GGUF is a file format, not a promise that every model is supported: other architectures, unsupported tensor layouts, and multimodal models are not supported by the current runtime. Ember checks the model metadata and tensors when loading and reports unsupported layouts.

## Install on Windows

Run this command in PowerShell to install the latest Windows release.

```powershell
irm https://raw.githubusercontent.com/vnky95/Ember/main/install.ps1 | iex
```

The bootstrap downloads the latest Windows ZIP and its SHA-256 file, verifies the archive, then runs the existing per-user installer. It does not require administrator access.

You can also install manually:

1. Open the [latest Ember release](https://github.com/vnky95/Ember/releases/latest).
2. Download `Ember-win-x64.zip` and extract it.
3. Double-click **Install Ember.cmd**.
4. Open a new PowerShell window and start a chat:

   ```powershell
   ember "C:\Models\Qwen2.5-0.5B-Instruct-Q4_K_S.gguf"
   ```

   Or use the optimized preset:

   ```powershell
   ember "C:\Models\Qwen2.5-0.5B-Instruct-Q4_K_S.gguf" --fast
   ```

The installer puts Ember under `%LOCALAPPDATA%\Programs\Ember` and adds that folder to your **user** PATH. It does not require administrator access. Open a new terminal after installation so it picks up the updated PATH. The extracted package includes an uninstaller.

**Model files are separate.** Download a compatible GGUF from its publisher, keep it wherever you like, and follow that model's license. Ember does not bundle or fetch model weights.

## Updating Ember

Run `ember --version` to see your installed version. If you have v0.1.0, close Ember and run the installation command above once to install the updater.

Starting with v0.1.1, installed Windows copies check GitHub Releases in the background when you open an interactive chat. If a newer version is available, a line above the prompt suggests `/update`. An offline check fails quietly. To skip automatic checks, set `$env:EMBER_NO_UPDATE_CHECK = '1'` before launching Ember.

Type `/update` in chat to check manually and install a newer release. Close any other Ember windows first. Ember saves the session, verifies the ZIP against its SHA-256 checksum, then closes so the updater can replace the executable. Once the updater finishes, start Ember again and use `/chats` to resume. Models and chat history stay in place.

## Uninstall

Run this from PowerShell or Command Prompt:

```powershell
ember uninstall
```

Ember opens the uninstaller, removes its installed program files and user PATH entry, then leaves model files and saved chats in place. Close other Ember windows before running the command. A development build outside the per-user installation folder cannot uninstall the installed copy.

## Build from source

The supported source build is Windows x64 with PowerShell and the MSYS2 UCRT64 GCC toolchain. Install GCC through MSYS2 (`mingw-w64-ucrt-x86_64-gcc`) and make its `ucrt64\bin` directory available on PATH. The build script also checks the standard `C:\msys64\ucrt64\bin` location.

From the project directory, run:

```powershell
.\scripts\build.ps1
.\build\ember.exe "C:\Models\your-model.gguf"
```

To build the Windows installer ZIP and its checksum locally:

```powershell
.\scripts\package-release.ps1
```

This writes:

- `out\Ember-win-x64.zip`
- `out\Ember-win-x64.zip.sha256`

The GitHub Actions workflow uses the same packaging script. It can be started manually or by pushing a version tag such as `v0.1.1`; a tag build publishes the ZIP and checksum as release assets.

## Commands

### Chat

```text
ember MODEL.gguf [CONTEXT] [MAX_NEW_TOKENS] [options]
ember chat MODEL.gguf [CONTEXT] [MAX_NEW_TOKENS] [options]
```

Passing a model path directly is a shortcut for `ember chat`. The default context is 2048 tokens and the default reply limit is 512 new tokens.

Examples:

```powershell
# Direct form
ember "C:\Models\model.gguf"

# Explicit chat command with a smaller reply limit
ember chat "C:\Models\model.gguf" 2048 128

# Resume a saved session
ember "C:\Models\model.gguf" --session=3
```

Common chat options:

| Option | What it does |
| --- | --- |
| `--fast` | Selects the fast CPU preset (Q8_K kernels, four workers, P-core placement, chunk size 64). |
| `--workers=N` | Set worker count from 1 to 16. |
| `--placement=os\|p\|e` | Request OS scheduling, P-core, or E-core placement. |
| `--chunk=N` | Set prompt prefill chunk size from 1 to 64. |
| `--session=N` | Resume a saved session by ID. |
| `--sessions-dir=DIR` | Choose where chat sessions are stored. |
| `--think` / `--no-think` | Show or hide model thinking text. |
| `--raw` | Use plain text prompts instead of the model's ChatML template. |
| `--no-timing` | Hide the per-reply timing footer. |
| `--repacked=FILE` | Load a matching Ember `.pforge` sidecar. |

### Generate from a prompt file

The prompt file must be UTF-8. Context and reply token limit are required:

```powershell
ember generate "C:\Models\model.gguf" .\prompt.txt 2048 128 --fast
```

### Inspect and tokenize

```powershell
ember inspect "C:\Models\model.gguf"
ember inspect "C:\Models\model.gguf" --tensors
ember tokenize "C:\Models\model.gguf" .\prompt.txt
```

`inspect` prints GGUF metadata and can list tensors. `tokenize` prints token IDs for the UTF-8 input file.

### Utilities and help

```powershell
ember cpu
ember help tools
ember help kernels
ember repack "C:\Models\model.gguf" .\model.pforge
```

`repack` creates a sidecar that can be selected with `--repacked=FILE`. Run `ember --help` or `ember COMMAND --help` for the current command syntax. The tools and kernel commands expose low-level diagnostics and benchmarks; they are intended for development and troubleshooting.

## Chat sessions and controls

Long prompts wrap as you type. Press **Alt+Enter** to insert a line break or **Enter** to send the entire draft. **Shift+Enter** and **Ctrl+J** also work when your terminal passes those shortcuts through. Use **Up** and **Down** to move between rows. At the first or last row, those keys browse input history.

On Windows, Ember stores chats in `%LOCALAPPDATA%\Ember\sessions` so you can resume them from any working directory. Use `--sessions-dir=DIR` to choose another location. To reopen earlier chats, launch Ember from the original working directory with `--sessions-dir=.pocketforge/sessions` and type `/chats`.

Type `/help` in chat to see all available commands. Useful commands include:

- `/chats` to list saved sessions.
- `/new [title]` to start another session.
- `/switch <id|title>` to resume a session.
- `/export <file.md>` to export a transcript.
- `/compact [focus]` to summarize older context and free context space.
- `/exit` to save and quit.

Press `?` for the keyboard guide. `Esc` stops generation; `Ctrl+T` toggles thinking display; `Shift+Tab` cycles CPU placement. Use `/help` for the full list and current behavior.

## Project notes

- Ember is a CPU inference implementation, not a wrapper around a hosted model API.
- Model memory use depends on the weights, context size, and runtime buffers. Start with the model publisher's requirements and use a context size your machine can hold.
- The repository contains no model weights. Third-party notices for bundled components are in [`licenses/`](licenses/).
- The Windows release is built by [GitHub Actions](https://github.com/vnky95/Ember/actions/workflows/windows-release.yml).
