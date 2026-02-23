import cv2
import numpy as np
import matplotlib.pyplot as plt


def processar_fruta(caminho_imagem):
    # 1. Carregamento
    img = cv2.imread(caminho_imagem)
    if img is None:
        print("Erro ao carregar a imagem!")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Pré-processamento
    # Conversão para cinza e aplicação de Blur para remover ruídos texturais da casca
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Detecção de Bordas (Canny)
    # Ajustamos os thresholds para capturar bem o contorno redondo
    edges = cv2.Canny(blur, threshold1=30, threshold2=100)

    # 4. Extração de Contornos
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Criar uma cópia para desenhar
    img_contours = img_rgb.copy()

    # Analisar e desenhar o maior contorno (geralmente a própria fruta)
    if contours:
        cnt = max(contours, key=cv2.contourArea)  # Pega o maior contorno detectado
        cv2.drawContours(img_contours, [cnt], -1, (0, 255, 0), 2)

        # Métricas
        area = cv2.contourArea(cnt)
        print(area)
        perimetro = cv2.arcLength(cnt, True)

        # Geometria: Encontrar o círculo mínimo que circunda a fruta
        (x, y), raio = cv2.minEnclosingCircle(cnt)
        centro = (int(x), int(y))
        raio = int(raio)
        cv2.circle(img_contours, centro, raio, (255, 0, 0), 2)  # Círculo azul de ajuste
    else:
        area, perimetro = 0, 0

    # 5. Visualização Profissional
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(img_rgb)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Bordas (Canny)")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Contorno e Ajuste")
    plt.imshow(img_contours)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    print(f"--- Resultados para: {caminho_imagem} ---")
    print(f"Área: {area:.2f} px²")
    print(f"Perímetro: {perimetro:.2f} px")
    print("-" * 40)


processar_fruta('5_100.jpg')