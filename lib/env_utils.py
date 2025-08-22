import os
import re
import platform

def load_env_file(env_path="env"):
    """
    Reads the .env file and returns a dictionary of environment variable names and values.
    Checks for the .env file in the following order:
      1. The provided env_path (default: ./env)
      2. The user's home directory as ~/.env
    Supports:
      - PowerShell: $env:VAR = "value" (Windows)
      - Bash/Linux/macOS/Android: export VAR="value" or VAR='value' or VAR=value
    Ignores comments and blank lines.
    """
    env_vars = {}
    # Try the provided path first
    if not os.path.exists(env_path):
        # Try ~/.env if not found
        home_env = os.path.expanduser("~/.env")
        if os.path.exists(home_env):
            env_path = home_env
        else:
            raise FileNotFoundError(f".env file not found at {env_path} or {home_env}")
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # --- Windows/PowerShell format ---
            # Example: $env:VAR = "value"
            match_ps = re.match(r"\$env:([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"](.*?)['\"]", line)
            if match_ps:
                key, value = match_ps.group(1), match_ps.group(2)
                env_vars[key] = value
                continue
            # --- Linux/macOS/Android/Bash export format ---
            # Example: export VAR="value" or export VAR='value' or export VAR=value
            match_export = re.match(r"export\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?(.*?)['\"]?$", line)
            if match_export:
                key, value = match_export.group(1), match_export.group(2)
                env_vars[key] = value
                continue
            # --- Linux/macOS/Android/Bash plain format ---
            # Example: VAR="value" or VAR='value' or VAR=value
            match_bash = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?(.*?)['\"]?$", line)
            if match_bash:
                key, value = match_bash.group(1), match_bash.group(2)
                env_vars[key] = value
    return env_vars

def set_env_vars(env_vars):
    """
    Sets the provided environment variables into os.environ for the current process.
    Args:
        env_vars (dict): Dictionary of environment variable names and values.
    Example:
        envs = load_env_file()
        set_env_vars(envs)
    """
    for key, value in env_vars.items():
        os.environ[key] = value

def __main__():
    # Detect OS
    system = platform.system().lower()
    if system == "windows":
        print("Detected system: Windows")
    elif system == "linux":
        # Check for Android (Linux kernel, but with 'android' in platform release or uname)
        if "android" in platform.platform().lower() or "android" in platform.release().lower():
            print("Detected system: Android")
        else:
            print("Detected system: Linux")
    elif system == "darwin":
        print("Detected system: macOS/Apple")
    else:
        print(f"Detected system: {system}")
    env_vars = load_env_file()
    set_env_vars(env_vars)
    for k, v in env_vars.items():
        print(f"{k} = {v}")