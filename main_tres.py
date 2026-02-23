import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Carregar imagem em escala de cinza
img = cv2.imread('5_100.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. Binarização de Otsu
# O valor '0' é ignorado porque o Otsu calcula o limiar ideal automaticamente
ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

print(f"Limiar calculado pelo Otsu: {ret}")

# 3. Operação Morfológica (Closing)
# Isso preenche pequenos buracos dentro da fruta (causados por reflexos de luz)
kernel = np.ones((5,5), np.uint8)
closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

# 4. Detecção de Contorno no resultado do Otsu
contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Desenhar o maior contorno para validação
img_final = img_rgb.copy()
if contours:
    maior_contorno = max(contours, key=cv2.contourArea)
    cv2.drawContours(img_final, [maior_contorno], -1, (0, 255, 0), 2)

# Visualização Comparativa
plt.figure(figsize=(15, 5))
plt.subplot(1, 4, 1); plt.title("Original"); plt.imshow(img_rgb)
plt.subplot(1, 4, 2); plt.title("Histograma"); plt.hist(gray.ravel(), 256, [0,256]); plt.axvline(ret, color='r')
plt.subplot(1, 4, 3); plt.title("Otsu + Closing"); plt.imshow(closing, cmap='gray')
plt.subplot(1, 4, 4); plt.title("Resultado Final"); plt.imshow(img_final)
plt.show()