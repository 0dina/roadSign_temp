# Traffic Sign Data Preparation

교통 표지판 데이터 변환, 증강, 합성, 라벨 시각화와 YOLO 학습 실험을 모아 둔 작업 저장소입니다.

## 파일 안내

| 파일·폴더 | 역할 |
| --- | --- |
| [data.yaml](data.yaml) | 16개 클래스와 train/validation/test 경로 |
| [dataset/](dataset/) | 이미지와 라벨 데이터 |
| [train_yolov8.ipynb](train_yolov8.ipynb) | YOLO 학습 노트북 |
| [Augmentation_Processing.py](Augmentation_Processing.py) | 데이터 증강 작업 |
| [Composing_One_Image.py](Composing_One_Image.py), [Composing_Many_Images.py](Composing_Many_Images.py) | 이미지 합성 작업 |
| [Absoluting_bbox.py](Absoluting_bbox.py) | 바운딩 박스 좌표 변환 |
| [Checking_bbox_shape.py](Checking_bbox_shape.py) | 바운딩 박스 형식 확인 |
| [Visuality_Bbox_All_images.py](Visuality_Bbox_All_images.py), [Visuality_Bbox_One_image.py](Visuality_Bbox_One_image.py) | 라벨 시각화 |

이 밖에 polygon-to-box 변환 방식별 스크립트와 실험용 파일이 함께 있습니다.

## 실행 준비

각 스크립트의 입력·출력 경로와 import를 먼저 확인하고, 사용할 작업만 선택해 실행하세요. 작업마다 경로 설정이 달라 전체를 순서대로 실행하는 단일 파이프라인은 제공하지 않습니다.

학습 노트북은 데이터 경로, 모델 가중치, GPU 환경을 먼저 맞춰야 합니다. `data.yaml`에는 Roboflow의 데이터셋 출처·버전·라이선스 기록이 포함되어 있습니다.

결과 비교를 정리한 별도 저장소는 [Integrated-Traffic-Sign-Detection](https://github.com/0dina/Integrated-Traffic-Sign-Detection)입니다.
