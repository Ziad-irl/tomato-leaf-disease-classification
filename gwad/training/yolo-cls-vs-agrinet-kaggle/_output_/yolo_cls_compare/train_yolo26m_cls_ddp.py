import json, sys, time
from ultralytics import YOLO

def load_model(name, fallback):
    candidates = [name] + [name.replace(a, b) for a, b in fallback.items() if name.startswith(a)]
    errors = []
    for candidate in candidates:
        try:
            return YOLO(f"{candidate}.pt"), candidate
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("Could not load pretrained weights: " + " | ".join(errors))

def main():
    cfg = json.loads(sys.argv[1])
    start = time.time()
    if cfg["resume"]:
        model = YOLO(cfg["last"])
        model.train(resume=True)
        used = cfg["model_name"]
    else:
        model, used = load_model(cfg["model_name"], cfg["fallback"])
        args = dict(
            data=cfg["data"], imgsz=cfg["imgsz"], epochs=cfg["epochs"],
            batch=cfg["batch"], device=cfg["device"], workers=cfg["workers"],
            project=cfg["project"], name="train", exist_ok=True,
            optimizer=cfg["optimizer"], lr0=cfg["lr0"], lrf=cfg["lrf"],
            cos_lr=cfg["cos_lr"], weight_decay=cfg["weight_decay"],
            warmup_epochs=cfg["warmup_epochs"], patience=cfg["patience"],
            amp=cfg["amp"], seed=cfg["seed"], deterministic=False,
            plots=True, val=True, cache=False, verbose=False
        )
        if cfg["label_smoothing"] > 0:
            args["label_smoothing"] = cfg["label_smoothing"]
        args.update(cfg["aug"])
        model.train(**args)
    print(json.dumps({"used": used, "minutes": (time.time()-start)/60}), flush=True)

if __name__ == "__main__":
    main()
