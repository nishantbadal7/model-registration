# model_registration

A lightweight JSON-driven registry for custom HuggingFace models. Register your model architectures without `trust_remote_code=True`.

## Quick Start

### 1. Add your model files

Put your `configuration.py` and `modeling.py` anywhere in your project:

```
my_project/
  model/
    configuration.py   # Your PretrainedConfig subclass
    modeling.py         # Your model class
  configs/
    model_config.json   # Architecture config (hidden size, layers, etc.)
  model_registration/
    ...
```

### 2. Update `model_registry.json`

Add an entry for your model:

```json
{
  "models": {
    "your-org/your-model": {
      "config_path": "../configs/model_config.json",
      "model_type": "YourModelType",
      "config_class": "model.configuration.YourConfig",
      "model_class": "model.modeling.YourModel"
    }
  }
}
```

| Field | Description |
|-------|-------------|
| `config_path` | Path to your config JSON. Relative paths resolve from the registry file's location. Absolute paths work too. |
| `model_type` | The string identifier for your architecture (must match `model_type` in your config class). |
| `config_class` | Dotted Python import path to your `PretrainedConfig` subclass. |
| `model_class` | Dotted Python import path to your model class. |

### 3. Use it

```python
from model_registration import get_model_config_path
from transformers import AutoModelForCausalLM

config = get_model_config_path("your-org/your-model")
model = AutoModelForCausalLM.from_pretrained("your-org/your-model", config=config)
```

That's it. No `trust_remote_code=True` needed.

## How It Works

When you `import model_registration`, the module:

1. Reads `model_registry.json`
2. Validates all entries (checks required fields, verifies config files exist)
3. Dynamically imports your config and model classes
4. Registers them with `AutoConfig` and `AutoModelForCausalLM`

After that, transformers knows about your model architecture and can load it natively.

## Multiple Model Variants

Different model sizes that share the same architecture only need separate config files:

```json
{
  "models": {
    "your-org/model-7B": {
      "config_path": "../configs/model_config_7b.json",
      "model_type": "YourModelType",
      "config_class": "model.configuration.YourConfig",
      "model_class": "model.modeling.YourModel"
    },
    "your-org/model-1.5B": {
      "config_path": "../configs/model_config_1_5b.json",
      "model_type": "YourModelType",
      "config_class": "model.configuration.YourConfig",
      "model_class": "model.modeling.YourModel"
    }
  }
}
```

The architecture is only registered once. The config JSON determines which variant you load.

## Multiple Architectures

You can register completely different model architectures in the same registry:

```json
{
  "models": {
    "org/dream-7B": {
      "config_path": "../configs/dream_config.json",
      "model_type": "Dream",
      "config_class": "dream.model.configuration_dream.DreamConfig",
      "model_class": "dream.model.modeling_dream.DreamModel"
    },
    "org/llada-8B": {
      "config_path": "../configs/llada_config.json",
      "model_type": "llada",
      "config_class": "llada.model.configuration_llada.LLaDAConfig",
      "model_class": "llada.model.modeling_llada.LLaDAModelLM"
    }
  }
}
```

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests run without transformers or torch installed.

## Project Structure

```
model_registration/
  __init__.py                    # Registration logic (imports + AutoConfig/AutoModel calls)
  model_registration_helper.py   # Pure stdlib helper (registry loading, validation, path resolution)
  model_registry.json            # Your model definitions
tests/
  test_model_registration.py     # Unit tests
```

## Requirements

- Python 3.9+
- `transformers` (for registration only — the helper and tests run without it)
