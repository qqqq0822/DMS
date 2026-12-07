"""Check CUDA torch and Ultralytics readiness."""

try:
    import torch
except Exception as exc:
    print("torch not ready:", exc)
    raise SystemExit(0)

print("torch", torch.__version__)
print("cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))

try:
    import ultralytics
    print("ultralytics", ultralytics.__version__)
except Exception as exc:
    print("ultralytics not ready:", exc)
