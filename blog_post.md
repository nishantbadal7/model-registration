# Stop Using trust_remote_code=True: A Simple Registry for Custom HuggingFace Models

If you've worked with custom HuggingFace models, you've probably written this line dozens of times:

```python
model = MyModel.from_pretrained("org/model-name", trust_remote_code=True)
```

It works. But it means you're downloading and executing arbitrary Python code from the Hub every time you load a model. For research prototypes that's fine. For anything beyond that, it's worth doing better.

We ran into this while working on [dLLM-Cache](https://github.com/Efficient-Large-Model/dLLM-Cache), where we manage three different model architectures (Fast_dLLM, Dream, LLaDA) across multiple codebases. Each one had its own ad-hoc way of wiring up configs and model classes. Adding a new model variant meant editing Python source code in multiple places.

So we built a small module that solves this with a JSON registry. Here's how it works.

## The Problem

When you create a custom HuggingFace model, you typically have:
- A `configuration.py` with your `PretrainedConfig` subclass
- A `modeling.py` with your model class
- Config JSON files with architecture parameters (hidden size, layers, etc.)

To use these, you either pass `trust_remote_code=True` everywhere (letting transformers pull code from the Hub), or you manually register your classes with `AutoConfig` and `AutoModel` by hardcoding imports in your codebase.

Both approaches have problems. The first runs unreviewed code. The second means every new model requires editing Python files.

## The Solution: A JSON Registry

Instead of hardcoding anything, we define models in a single JSON file:

```json
{
  "models": {
    "Efficient-Large-Model/Fast_dLLM_v2_7B": {
      "config_path": "../configs/model_config_7b.json",
      "model_type": "Fast_dLLM_Qwen",
      "config_class": "model.configuration.Fast_dLLM_QwenConfig",
      "model_class": "model.modeling.Fast_dLLM_QwenForCausalLM"
    },
    "Efficient-Large-Model/Fast_dLLM_v2_1.5B": {
      "config_path": "../configs/model_config_1_5b.json",
      "model_type": "Fast_dLLM_Qwen",
      "config_class": "model.configuration.Fast_dLLM_QwenConfig",
      "model_class": "model.modeling.Fast_dLLM_QwenForCausalLM"
    }
  }
}
```

Each model entry has four fields:
- **config_path** — where the config JSON lives (relative or absolute)
- **model_type** — the string transformers uses internally to identify the architecture
- **config_class** — dotted Python import path to your `PretrainedConfig` subclass
- **model_class** — dotted Python import path to your model class

Adding a new model is now a JSON edit. No Python to touch.

## How Registration Works

At import time, the module reads the registry, dynamically imports the classes, and registers them with transformers:

```python
def register_models():
    loaded_registry = load_model_registry(REGISTRY_PATH)

    for model_type, config_class, model_class in resolve_model_classes(loaded_registry):
        AutoConfig.register(model_type, config_class)
        AutoModelForCausalLM.register(config_class, model_class)

register_models()
```

The `resolve_model_classes` function handles the dynamic import — it takes a dotted path like `model.configuration.Fast_dLLM_QwenConfig`, splits it into module path and class name, and uses `importlib.import_module` to load it. This is the same mechanism Django, Flask, and Celery use to reference classes by string.

After registration, your calling code stays clean:

```python
from model_registration import get_model_config_path

config = get_model_config_path("Efficient-Large-Model/Fast_dLLM_v2_7B")
model = AutoModelForCausalLM.from_pretrained(model_path, config=config)
```

No `trust_remote_code`. No hardcoded imports.

## Design Decisions

**Separation of concerns.** The registry helper (`model_registration_helper.py`) is pure stdlib Python — no transformers, no torch. This means it's trivially testable without installing heavy ML dependencies. The transformers-specific registration lives in `__init__.py`, which is just a few lines.

**Validation at load time.** The registry validates everything upfront: missing fields, empty model lists, config files that don't exist. You get a clear error message immediately, not a cryptic failure ten minutes into training.

**Config paths are flexible.** Each model points directly to its config file. Paths can be relative (resolved from the registry file's location) or absolute. Configs don't need to live in the same directory.

**One registration per architecture.** Multiple model variants (7B, 1.5B) can share the same `model_type`, config class, and model class. The registry deduplicates — it only registers the architecture once. The config JSON is what determines which variant you get.

## Testing Without ML Dependencies

One challenge: how do you unit test a module that lives inside a package that imports transformers? Our solution was to import the helper file directly by path, bypassing the package `__init__.py` entirely:

```python
import importlib.util

_HELPER_PATH = Path(__file__).resolve().parent.parent / "model_registration" / "model_registration_helper.py"
_spec = importlib.util.spec_from_file_location("model_registration_helper", _HELPER_PATH)
_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helper)
```

This lets us test all the registry logic — loading, validation, path resolution — with zero ML dependencies. The test suite runs in under a second.

## When This Is Useful

This pattern applies whenever you're working with custom HuggingFace model architectures. Specifically:

- You've forked a model and modified its architecture
- You manage multiple model variants with different configs
- You want to stop relying on `trust_remote_code=True`
- You're working across multiple model codebases and want a consistent registration pattern

It's not a lot of code. The whole module is three files and a JSON. But it turns "edit Python, hope you got the imports right" into "edit JSON, done."

## Try It

The code is available at [link to repo]. Clone it, drop in your model files, update `model_registry.json`, and you're set.

```bash
git clone [repo-url]
cd model_registration
# Add your model to model_registry.json
python -m pytest tests/ -v  # Run the tests
```

If you have questions or want to contribute, open an issue. We'd especially like to hear from folks managing multiple custom architectures — that's where this pattern really shines.
