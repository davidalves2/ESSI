import fiftyone as fo
import fiftyone.zoo as foz
from ultralytics import YOLO

if __name__ == "__main__":
    dataset = foz.load_zoo_dataset("kitti", split="train")
    dataset.persistent = True
    campo = "yolo_predictions"
    pendentes = dataset
    if campo in dataset.get_field_schema():
        pendentes = dataset.exists(campo, bool=False)

    if len(pendentes):
        model = YOLO("yolov8n.pt")
        pendentes.apply_model(model, label_field=campo, confidence_thresh=0.15)
    else:
        print("A reutilizar as previsões guardadas no KITTI.")

    session = fo.launch_app(dataset)
    session.wait()
