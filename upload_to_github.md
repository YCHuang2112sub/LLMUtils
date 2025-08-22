# Steps to Upload LLMUtils to GitHub

Since there are permission issues with git on this mounted drive, please follow these manual steps:

## 1. Copy the project to a local directory

Copy the entire LLMUtils folder to a local directory where git has proper permissions (e.g., C:\Projects\ on Windows or ~/Projects on Linux/Mac).

## 2. Initialize Git Repository

Open a terminal in the copied LLMUtils directory and run:

```bash
git init
git config --global init.defaultBranch main  # If not already done
```

## 3. Verify .gitignore

Make sure the .gitignore file is present and your .env file is listed in it (it is).

## 4. Add all files

```bash
git add .
git status  # Verify .env is NOT in the list of files to be committed
```

## 5. Create initial commit

```bash
git commit -m "Initial commit: LLMUtils library for unified LLM interaction

- Unified interface for OpenAI, Claude, Gemini, Ollama, and HuggingFace
- Advanced response validation with conditioner system
- Batch processing utilities
- Tool/function calling support
- Cross-platform environment management
- Comprehensive examples and documentation"
```

## 6. Add GitHub remote

```bash
git remote add origin git@github.com:YCHuang2112sub/LLMUtils.git
```

## 7. Push to GitHub

```bash
git branch -M main  # Ensure branch is named main
git push -u origin main
```

## Important Files Created

✅ **CLAUDE.md** - Guidance for Claude Code when working with this repository
✅ **README.md** - Comprehensive documentation with examples
✅ **.gitignore** - Excludes sensitive files like .env and caches
✅ **example_conditioner_with_env.py** - Complete examples with environment setup

## Project Structure Ready for GitHub

```
LLMUtils/
├── lib/
│   ├── llm_utils.py
│   ├── llm_claude_utils.py
│   ├── env_utils.py
│   ├── json_utils.py
│   ├── claude_batch_process_utils.py
│   ├── gemini_batch_process_utils.py
│   └── llm_conditioner/
│       ├── llm_conditioner_utils.py
│       └── examples/
│           ├── example_conditioner_usage.py
│           └── example_conditioner_with_env.py
├── .gitignore
├── CLAUDE.md
└── README.md
```

## Security Note

⚠️ **IMPORTANT**: Never commit your .env file! The .gitignore is configured to exclude it.

Before pushing, double-check that your API keys are not in any committed files:

```bash
git diff --cached  # Review what will be committed
```

## After Upload

Once uploaded, your repository will be available at:
https://github.com/YCHuang2112sub/LLMUtils

You can then clone it anywhere with:
```bash
git clone git@github.com:YCHuang2112sub/LLMUtils.git
```