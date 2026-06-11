from ultralytics import YOLO
import sys
import os

# Загружаем модель
model = YOLO('best.pt')

if len(sys.argv) < 2:
    print("Использование: python detect.py <путь_к_картинке>")
    sys.exit(1)

image_path = sys.argv[1]

if not os.path.exists(image_path):
    print(f"Ошибка: файл {image_path} не найден")
    sys.exit(1)

# Распознаём мусор
results = model(image_path)

# Сохраняем результат
results[0].save('result.jpg')
print(f"Результат сохранён как result.jpg")

# Показываем результат
results[0].show()