import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

# detect face
mtcnn = MTCNN(image_size=160)

# model embedding
resnet = InceptionResnetV1(pretrained='vggface2').eval()

img1 = Image.open("face_img\HD_2.jpg")
img2 = Image.open("face_img\CQ_1.jpg").convert("RGB")
face1 = mtcnn(img1)
face2 = mtcnn(img2)

face1 = face1.unsqueeze(0)
face2 = face2.unsqueeze(0)

emb1 = resnet(face1)
emb2 = resnet(face2)

# tính distance
distance = torch.dist(emb1, emb2)

print(distance)