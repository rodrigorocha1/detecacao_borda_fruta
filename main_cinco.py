import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2gray


def gerar_imagem(img, titulo):
    cv2.imshow(titulo, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Carregamento da imagem
img = cv2.imread('5_100.jpg') # Abrir imagem
if img is None:
    raise FileNotFoundError("Imagem não encontrada! Verifique o caminho.")

# Conversão para cinza
cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Abrir imagem


# ----------------- Funções de limiarização -----------------
def exibir_limiarizacao(gray, limiar=225):
    _, thresh_binary = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY)
    _, thresh_binary_inv = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY_INV)
    _, thresh_trunc = cv2.threshold(gray, limiar, 255, cv2.THRESH_TRUNC)
    _, thresh_to_zero = cv2.threshold(gray, limiar, 255, cv2.THRESH_TOZERO)
    _, thresh_to_zero_inv = cv2.threshold(gray, limiar, 255, cv2.THRESH_TOZERO_INV)

    titulos = ['Imagem original', 'Binary', 'Binary inv', 'Trunc', 'To zero', 'To zero inv']
    imagens = [gray, thresh_binary, thresh_binary_inv, thresh_trunc, thresh_to_zero, thresh_to_zero_inv]

    plt.figure(figsize=(18, 12))
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(imagens[i], cmap='gray')
        plt.title(titulos[i])
        plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.savefig('limiarizacao.png')
    plt.close()

    return thresh_binary, thresh_binary_inv, thresh_trunc, thresh_to_zero, thresh_to_zero_inv


def limiarizacao_adaptativa(gray, limiar=140, block_size=11, C=9):
    _, limiar_global = cv2.threshold(gray, limiar, 255, cv2.THRESH_BINARY)
    limiar_media = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, C)
    limiar_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C)

    imagens = [gray, limiar_global, limiar_media, limiar_gauss]
    titulos = ['Imagem original', 'Limiarização global', 'Limiarização adaptativa - média',
               'Limiarização adaptativa - gaussiana']

    plt.figure(figsize=(18, 12))
    for i in range(4):
        plt.subplot(2, 2, i + 1)
        plt.imshow(imagens[i], cmap='gray')
        plt.title(titulos[i])
        plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.savefig('limiarizacao_adaptativa.png')
    plt.close()

    return limiar_global, limiar_media, limiar_gauss


# ----------------- Função de segmentação de bordas -----------------
def segmentacao_bordas(gray):
    desfoque = cv2.GaussianBlur(gray, (5, 5), 0) # Incluir prepocessamento

    sobel_x = cv2.Sobel(desfoque, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(desfoque, cv2.CV_64F, 0, 1, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x)
    sobel_y = cv2.convertScaleAbs(sobel_y)
    sobel = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

    canny = cv2.Canny(desfoque, 80, 140)

    kernel = np.ones((3, 3), np.uint8)
    dilatacao = cv2.dilate(canny, kernel, iterations=2)
    erosao = cv2.erode(dilatacao, kernel, iterations=1)

    imagens = [gray, sobel, canny, erosao]
    titulos = ['Imagem Original', 'Sobel', 'Canny Edge', 'Canny Edge + Fechamento']

    plt.figure(figsize=(18, 12))
    for i in range(4):
        plt.subplot(2, 2, i + 1)
        plt.imshow(imagens[i], cmap='gray')
        plt.title(titulos[i])
        plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.savefig('segmentacao_bordas.png')
    plt.close()

    return sobel, canny, erosao


def flatten_img(img):
    altura, largura = img.shape[0], img.shape[1]
    img_flat = img.reshape(altura * largura)
    return img_flat


def segmenta2regioes(img):
    pixels = flatten_img(img).copy()
    media = pixels.mean()
    for i in range(len(pixels)):
        if pixels[i] > media:
            pixels[i] = 255
        else:
            pixels[i] = 0
    seg_regiao = pixels.reshape(img.shape[0], img.shape[1])
    return seg_regiao


def segmenta3regioes(img):
    pixels = flatten_img(img).copy()
    for i in range(len(pixels)):
        if pixels[i] > 0.66:
            pixels[i] = 255
        elif pixels[i] > 0.33:
            pixels[i] = 127
        else:
            pixels[i] = 0
    seg_regiao = pixels.reshape(img.shape[0], img.shape[1])
    return seg_regiao


def segmenta4regioes(img):
    pixels = flatten_img(img).copy()
    for i in range(len(pixels)):
        if pixels[i] > 0.75:
            pixels[i] = 3
        elif pixels[i] > 0.5:
            pixels[i] = 2
        elif pixels[i] > 0.25:
            pixels[i] = 1
        else:
            pixels[i] = 0
    seg_regiao = pixels.reshape(img.shape[0], img.shape[1])
    return seg_regiao


def segmenta5regioes(img):
    pixels = flatten_img(img).copy()
    for i in range(len(pixels)):
        if pixels[i] > 0.8:
            pixels[i] = 4
        elif pixels[i] > 0.6:
            pixels[i] = 3
        elif pixels[i] > 0.4:
            pixels[i] = 2
        elif pixels[i] > 0.2:
            pixels[i] = 1
        else:
            pixels[i] = 0
    seg_regiao = pixels.reshape(img.shape[0], img.shape[1])
    return seg_regiao


def segmentacao_regiao(img, cmap='gray'):
    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = rgb2gray(original)  # agora tem 3 canais RGB
    segment2R = segmenta2regioes(gray)
    segment3R = segmenta3regioes(gray)
    segment4R = segmenta4regioes(gray)
    segment5R = segmenta5regioes(gray)

    titulos = ['Imagem Original', '2 Regiões', '3 Regiões', '4 Regiões', '5 Regiões', 'Original (1 canal)']
    imagens = [original, segment2R, segment3R, segment4R, segment5R, gray]

    fig = plt.gcf()
    fig.set_size_inches(18, 10)
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(imagens[i], cmap)
        plt.title(titulos[i])
        plt.xticks([]), plt.yticks([])

    plt.subplots_adjust(wspace=0.05)
    plt.savefig('segmentacao_regiao.png')
    plt.close()

segmentacao_regiao(cinza)
# ----------------- Executando funções -----------------
*outros, thresh_to_zero_inv = exibir_limiarizacao(cinza, 225)
lim_global, lim_media, lim_gauss = limiarizacao_adaptativa(cinza)
sobel, canny, erosao = segmentacao_bordas(cinza)

# ----------------- Detecção de contornos -----------------
bordas = cv2.Canny(thresh_to_zero_inv, 30, 120) # Canny edgem estrategia / Deve criar a estratégia sobel  e Laplacian
contornos, hierarquia = cv2.findContours(bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # Extrair contornos

if contornos:
    cnt = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimetro = cv2.arcLength(cnt, True)
    (x, y), raio = cv2.minEnclosingCircle(cnt)
    centro = (int(x), int(y))

    print("Centro:", centro) # Calcular métricas
    print("Área:", area)  # Calcular métricas
    print("Perímetro:", perimetro)  # Calcular métricas
    print("Raio do círculo mínimo:", raio)  # Calcular métricas
