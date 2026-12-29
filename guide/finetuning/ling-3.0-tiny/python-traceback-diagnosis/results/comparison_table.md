### Base vs. QLoRA Comparison (Test Set N=150)

| Metric | Ling-3.0-tiny Base (4-bit) | Ling-3.0-tiny QLoRA (4-bit) | Improvement |
| :--- | ---: | ---: | ---: |
| JSON Schema Compliance Rate ↑ | 14.67% | 96.67% | +82.00 pp |
| Root-Cause Macro-F1 (20 classes) ↑ | 0.1452 | 0.9219 | +0.7767 |
| Faulty Line Accuracy ↑ | 52.00% | 85.33% | +33.33 pp |
| Sandbox Exec Pass@1 ↑ | 32.00% | 76.67% | +44.67 pp |
| Exception Type Accuracy (10 classes) ↑ | 100.00% | 97.33% | -2.67 pp |

#### Per-Exception Sandbox Exec Pass@1 Breakdown

| Exception Type | N | Base Exec Pass@1 | QLoRA Exec Pass@1 | Improvement |
| :--- | ---: | ---: | ---: | ---: |
| `KeyError` | 15 | 20.00% | 93.33% | +73.33 pp |
| `IndexError` | 15 | 33.33% | 60.00% | +26.67 pp |
| `TypeError` | 15 | 40.00% | 66.67% | +26.67 pp |
| `ValueError` | 15 | 40.00% | 66.67% | +26.67 pp |
| `AttributeError` | 15 | 46.67% | 93.33% | +46.66 pp |
| `ZeroDivisionError` | 15 | 40.00% | 100.00% | +60.00 pp |
| `UnboundLocalError` | 15 | 0.00% | 26.67% | +26.67 pp |
| `NameError` | 15 | 66.67% | 93.33% | +26.66 pp |
| `RecursionError` | 15 | 0.00% | 80.00% | +80.00 pp |
| `AssertionError` | 15 | 33.33% | 86.67% | +53.34 pp |
