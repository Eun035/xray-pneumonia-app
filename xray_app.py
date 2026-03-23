import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
import io
import os

# =========================================================
# 1. 기본 설정 및 모델 로드
# =========================================================
st.set_page_config(page_title="폐렴 진단 AI", layout="wide")
IMG_SIZE = 150

@st.cache_resource
# 기존에 넣었던 dummy_input 코드를 완전히 지우고 깔끔하게 원상복구 합니다.
@st.cache_resource
def load_xray_model():
    """모델을 한 번만 메모리에 로드하여 속도를 최적화합니다."""
    model_path = 'pneumonia_model.h5'
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_xray_model()

# =========================================================
# 2. 핵심 함수 정의 (전처리 및 Grad-CAM)
# =========================================================
# 수정된 코드 (에러 완벽 해결!)
def get_last_conv_layer(model):
    """모델에서 'conv'라는 이름이 들어간 마지막 레이어를 자동으로 찾습니다."""
    for layer in reversed(model.layers):
        # 복잡한 형태 검사를 빼고, 이름에 'conv'가 들어있는지만 안전하게 확인합니다.
        if 'conv' in layer.name.lower():
            return layer.name
    return None

# 에러가 났던 make_gradcam_heatmap 함수를 통째로 아래 코드로 교체해주세요!
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """최신 Keras 3.x 환경에서도 100% 작동하는 완벽한 Grad-CAM 추출 함수"""
    
    # 1. 모델 내부를 열어보는 대신, 새로운 투명 유리 모델을 조립합니다.
    inputs = tf.keras.Input(shape=(150, 150, 1))
    x = inputs
    last_conv_output = None
    
    # 2. 기존 모델의 층(Layer)들을 하나씩 통과시키며 연결합니다.
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            last_conv_output = x # 우리가 보고 싶은 마지막 합성곱 층의 결과물 저장
            
    # 3. 입구(inputs)부터 출구(x)까지 연결된 투명한 모델 생성
    grad_model = tf.keras.Model(inputs, [last_conv_output, x])
    
    # 4. 에러 없이 깔끔하게 기울기(Gradient) 계산
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, 0]
        
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()

def apply_gradcam_to_image(original_img_array, heatmap, alpha=0.4):
    """히트맵을 원본 흑백 이미지 위에 컬러로 합성합니다."""
    img_rgb = cv2.cvtColor(original_img_array, cv2.COLOR_GRAY2RGB)
    heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    
    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    
    superimposed_img = heatmap_color * alpha + img_rgb * (1 - alpha)
    return np.clip(superimposed_img, 0, 255).astype(np.uint8)

# =========================================================
# 3. UI 레이아웃 구성
# =========================================================
st.title("🩺 X-Ray 폐렴 분류 + Grad-CAM 시각화")
st.markdown("흉부 X-Ray 이미지를 업로드하면 인공지능이 폐렴 여부를 즉시 분석하고 집중 영역을 시각화합니다.")

if model is None:
    st.error("❌ 'pneumonia_model.h5' 파일을 찾을 수 없습니다. 모델 파일이 같은 폴더에 있는지 확인해주세요.")
    st.stop()

# 사이드바 설정
st.sidebar.header("⚙️ 분석 설정")
threshold = st.sidebar.slider("신뢰도 임계값 (Threshold)", min_value=0.3, max_value=0.7, value=0.5, step=0.01)
st.sidebar.info("임계값을 낮추면 폐렴에 더 민감하게 반응(과잉진단 주의), 높이면 더 보수적으로 판단(위험군 누락 주의)합니다.")

# 메인 화면: 파일 업로더
uploaded_file = st.file_uploader("X-Ray 이미지를 업로드하세요 (JPG, PNG 지원)", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # 1) 이미지 읽기 및 전처리 (PIL -> Numpy -> 150x150 Grayscale)
    image = Image.open(uploaded_file)
    img_array_gray = np.array(image.convert('L')) # 원본 비율 흑백 배열
    
    # 딥러닝 입력용으로 리사이즈 및 정규화
    img_resized = cv2.resize(img_array_gray, (IMG_SIZE, IMG_SIZE))
    img_tensor = img_resized.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    
    with st.spinner('AI가 X-Ray를 정밀 분석 중입니다...'):
        # 2) 모델 예측
        prediction = model.predict(img_tensor)[0][0]
        
        # 임계값에 따른 결과 판별
        if prediction >= threshold:
            result_label = "🚨 폐렴 (PNEUMONIA)"
            prob_percent = float(prediction)
            result_color = "inverse" # st.metric 붉은색 표시용
        else:
            result_label = "✅ 정상 (NORMAL)"
            prob_percent = float(1 - prediction)
            result_color = "normal"
            
        # 3) Grad-CAM 생성
        last_conv = get_last_conv_layer(model)
        if last_conv:
            heatmap = make_gradcam_heatmap(img_tensor, model, last_conv)
            overlay_img = apply_gradcam_to_image(img_array_gray, heatmap, alpha=0.5)
        else:
            overlay_img = img_array_gray
            st.warning("모델에서 Convolution 레이어를 찾지 못해 Grad-CAM을 생략합니다.")

    # 4) 3열 레이아웃 출력
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("원본 X-Ray")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("Grad-CAM 분석")
        st.image(overlay_img, use_container_width=True)
        
    with col3:
        st.subheader("AI 예측 결과")
        # st.metric으로 큰 글씨 강조
        st.metric(label="진단 결과", value=result_label, delta=f"기준 임계값: {threshold:.2f}", delta_color=result_color)
        
        # st.progress로 확률 게이지 표시 (0.0 ~ 1.0 범위)
        st.write(f"**확률 (Confidence): {prob_percent * 100:.2f}%**")
        st.progress(max(0.0, min(1.0, prob_percent))) # 안전장치 (0~1 사이로 제한)
        
        # 5) 결과 다운로드 버튼 구현
        st.markdown("---")
        result_pil = Image.fromarray(overlay_img)
        buf = io.BytesIO()
        result_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()
        
        st.download_button(
            label="📥 분석 결과 이미지 다운로드",
            data=byte_im,
            file_name="gradcam_result.png",
            mime="image/png"
        )