import cv2
import matplotlib.pyplot as plt
import numpy as np


def gerar_imagem(img, titulo):
    cv2.imshow(titulo, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


img = cv2.imread('5_100.jpg')
# gerar_imagem(img, 'original')
# converter para a escala de cinza

cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# gerar_imagem(cinza, 'cinza')

# Limiarização
limiar = 225



def exibir_limiarizacao(gray, limiar = 127):
  _, thresh_binary = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY)
  _, thresh_binary_inv = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY_INV)
  _, thresh_trunc = cv2.threshold(gray, limiar, 255, cv2.THRESH_TRUNC)
  _, thresh_to_zero = cv2.threshold(gray, limiar, 255, cv2.THRESH_TOZERO)
  _, thresh_to_zero_inv = cv2.threshold(gray, limiar, 255, cv2.THRESH_TOZERO_INV)

  titulos = ['Imagem original', 'Binary', 'Binary inv', 'Trunc', 'To zero', 'To zero inv']
  imagens = [img, thresh_binary, thresh_binary_inv, thresh_trunc, thresh_to_zero, thresh_to_zero_inv]

  fig = plt.gcf()
  fig.set_size_inches(18,12)

  for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(cv2.cvtColor(imagens[i], cv2.COLOR_BGR2RGB), cmap = 'gray')
    plt.title(titulos[i])
    plt.xticks([]),plt.yticks([])
  plt.show()

blur = cv2.GaussianBlur(cinza, (5,5), 0)

# Binarização usando Otsu
valor, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
print(valor)
cv2.imshow("Otsu", mask)
cv2.waitKey(0)

histograma, bins = np.histogram(cinza, 256, (0.0,256.0))
plt.plot(histograma)
plt.show()