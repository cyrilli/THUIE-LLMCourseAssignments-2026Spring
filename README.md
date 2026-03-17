# How to use uv to manage Python packages and virtual environment

We will be using uv to manage the packages.

## 1. Install uv

Uv can be installed as follows, depending on your operating system.

<br>

**macOS and Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

<br>

**Windows**

```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | more"
```



> **Note:**
> For more installation options, please refer to the official [uv documentation](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer).


## 2. Install Python packages and dependencies

To install all required packages for this course (including assignment tooling like `transformers`), run the following commands from the repository root:

```bash
uv sync --dev --python 3.11
uv sync --group bonus
```

> **Note:**
> If you do not have Python 3.11 available on your system, uv will download and install it for you.

> If you have problems with the following commands above due to certain dependencies (for example, if you are using Windows), you can always fall back to regular pip:
> `uv add pip`
> `uv run python -m pip install -U -r requirements.txt`

Note that the `uv sync` command above will create a separate virtual environment via the `.venv` subfolder. (In case you want to delete your virtual environment to start from scratch, you can simply delete the `.venv` folder.)

You can install new packages, that are not specified in the `pyproject.toml` via `uv add`, for example:

```bash
uv add packaging
```

And you can remove packages via `uv remove`, for example,

```bash
uv remove packaging
```

## 3. Run Python code

<br>

Your environment should now be ready to run the code in the repository.

Optionally, you can run an environment check by executing the `python_environment_check.py` script in this repository:

```bash
uv run python python_environment_check.py
```

**Skipping the `uv run` command**

If you find typing `uv run` cumbersome, you can manually activate the virtual environment as described below.

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```bash
.venv\Scripts\activate
```

Then, you can run scripts via

```bash
python name_of_your_script.py
```

## 4. Start working on an assignment

After your environment is ready, open the folder for the assignment you are currently working on and read its `README.md` carefully.

For example, for Assignment 1 you should go to:

```bash
cd assignment_01_bpe_tokenizer
```

Then read the assignment instructions in:

```bash
assignment_01_bpe_tokenizer/README.md
```

Each assignment folder contains its own instructions, starter code, tests, and any task-specific scripts.