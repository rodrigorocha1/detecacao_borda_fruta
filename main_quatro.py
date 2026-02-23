import cv2
import matplotlib.pyplot as plt
import numpy as np


def gerar_imagem(img, titulo):
    cv2.imshow(titulo, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


img = cv2.imread('5_100.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lower_bound = np.array([0, 50, 50])
upper_bound = np.array([179, 255, 255])
mask = cv2.inRange(hsv, lower_bound, upper_bound)
fg = cv2.bitwise_and(img, img, mask=mask)
gerar_imagem(fg, 'FG')

# gerar_imagem(img, 'Gerar Imagem')

# Conversão para cinza e aplicação de Blur para remover ruídos texturais da casca
# cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# blur = cv2.GaussianBlur(cinza, (5,5), 0)
#
# bordas = cv2.Canny(blur, threshold1=30, threshold2=100)
#
#
# contornos, hierarquia = cv2.findContours(bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#
# imagem_contorno = img_rgb.copy()

# if contornos:
#   cnt = max(contornos, key=cv2.contourArea)
#   cv2.drawContours(imagem_contorno, [cnt], -1, (0, 255, 0), 2)
#
#   area = cv2.contourArea(cnt)
#   perimetro = cv2.arcLength(cnt, True)
#   print(area, perimetro)
#   (x, y), raio = cv2.minEnclosingCircle(cnt)
#   centro = (int(x), int(y))
#   raio = int(raio)
#   cv2.circle(imagem_contorno, centro, raio, (255, 0, 0), 2)  # Círculo azul de ajuste
#
# else:
#   area, perimetro = 0, 0
#
# # 5. Visualização Profissional
# plt.figure(figsize=(12, 6))
#
# plt.subplot(1, 3, 1)
# plt.title("Original")
# plt.imshow(img_rgb)
# plt.axis('off')
#
# plt.subplot(1, 3, 2)
# plt.title("Bordas (Canny)")
# plt.imshow(bordas, cmap='gray')
# plt.axis('off')
#
# plt.subplot(1, 3, 3)
# plt.title("Contorno e Ajuste")
# plt.imshow(imagem_contorno)
# plt.axis('off')
#
# plt.tight_layout()
# plt.show()
#
