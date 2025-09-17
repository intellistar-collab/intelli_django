import torch
import cv2
import numpy as np
from PIL import Image
from models.deformable_detr import build_model
from util.misc import nested_tensor_from_tensor_list

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _, postprocessors = build_model()
checkpoint = torch.load("weights/deformable_detr_swin_l.pth", map_location=device)
model.load_state_dict(checkpoint['model'])
model.to(device)
model.eval()

cap = cv2.VideoCapture("input_video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img_tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    inputs = nested_tensor_from_tensor_list([img_tensor])

    with torch.no_grad():
        outputs = model(inputs)

    target_sizes = torch.tensor([img.size[::-1]], device=device)
    results = postprocessors["bbox"](outputs, target_sizes)[0]

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        if label == 1 and score > 0.5:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
