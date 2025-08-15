from ultralytics import YOLO

model = YOLO("runs/detect/train10/weights/best.pt")

model.predict(
    source="runs/detect/predict/testing_images/1000_F_195171612_A0jzGH8OuWV56r4Qb9h6qKaV6SMQP3TP (1).jpg",  # or "test/images" or a specific image like "valid/images/img1.jpg"
    show=True ,
    save=True # set to False if you don't want popup windows
)
