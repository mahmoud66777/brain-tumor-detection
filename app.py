import streamlit as st
import numpy as np
import cv2
from PIL import Image

st.set_page_config(page_title="Brain Tumor Detector", layout="centered")
st.title("🧠 Smart Brain Tumor Detector")
st.write("This app detects tumors from brain MRI scans using brightness & shape filtering.")

def resize_for_display(img, max_width=512):
    h, w = img.shape[:2]
    if w > max_width:
        ratio = max_width / w
        return cv2.resize(img, (int(w * ratio), int(h * ratio)))
    return img

uploaded = st.file_uploader("Upload a brain MRI scan (.jpg or .png)", type=["jpg", "png"])

if uploaded is not None:
    st.image(uploaded, caption="Uploaded Image", use_container_width=True)
    
    img = Image.open(uploaded).convert('RGB')
    img_array = np.array(img)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Otsu thresholding to extract brain
    _, brain_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel)
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_OPEN, kernel)
    brain_mask = cv2.erode(brain_mask, kernel, iterations=1)

    masked_gray = cv2.bitwise_and(gray, brain_mask)
    brain_pixels = masked_gray[brain_mask > 0]

    if len(brain_pixels) > 0:
        threshold_85 = np.percentile(brain_pixels, 85)
        threshold_90 = np.percentile(brain_pixels, 90)
        threshold_95 = np.percentile(brain_pixels, 95)

        bright_mask_85 = (masked_gray > threshold_85) & (masked_gray > 50)
        bright_mask_90 = (masked_gray > threshold_90) & (masked_gray > 70)
        bright_mask_95 = (masked_gray > threshold_95) & (masked_gray > 90)

        brain_area = np.sum(brain_mask > 0)
        bright_85_pct = (np.sum(bright_mask_85) / brain_area) * 100
        bright_90_pct = (np.sum(bright_mask_90) / brain_area) * 100
        bright_95_pct = (np.sum(bright_mask_95) / brain_area) * 100

        cnt85, _ = cv2.findContours(bright_mask_85.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt90, _ = cv2.findContours(bright_mask_90.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt95, _ = cv2.findContours(bright_mask_95.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        def filter_regions(contours, gray_img, brightness_thresh):
            valid = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < 50:
                    continue
                peri = cv2.arcLength(c, True)
                if peri == 0:
                    continue
                circularity = 4 * np.pi * area / (peri ** 2)
                if circularity < 0.3:
                    continue
                mask = np.zeros_like(gray_img)
                cv2.drawContours(mask, [c], -1, 255, -1)
                mean_val = cv2.mean(gray_img, mask=mask)[0]
                if mean_val < brightness_thresh:
                    continue
                valid.append(c)
            return valid

        filtered_85 = filter_regions(cnt85, gray, 90)
        filtered_90 = filter_regions(cnt90, gray, 100)
        filtered_95 = filter_regions(cnt95, gray, 110)

        max_region_85 = max([cv2.contourArea(c) for c in filtered_85], default=0)
        max_region_90 = max([cv2.contourArea(c) for c in filtered_90], default=0)
        max_region_95 = max([cv2.contourArea(c) for c in filtered_95], default=0)

        tumor_detected = False
        confidence = "Unknown"
        if (max_region_85 > 100 and bright_85_pct > 0.5) or (max_region_90 > 50 and bright_90_pct > 0.3):
            tumor_detected = True
            confidence = "Very High - Large bright mass detected"
        elif (max_region_90 > 30 and bright_90_pct > 0.2) or (max_region_95 > 25 and bright_95_pct > 0.1):
            tumor_detected = True
            confidence = "High - Significant bright regions detected"
        elif (max_region_95 > 20 and bright_95_pct > 0.05) or (len(filtered_90) >= 1 and bright_90_pct > 0.1):
            tumor_detected = True
            confidence = "Medium - Possible tumor regions detected"

        st.write("---")
        st.write("**🔍 DEBUG INFO:**")
        st.write(f"**85th percentile:** {bright_85_pct:.2f}% bright, max region: {max_region_85:.0f}px, regions: {len(filtered_85)}")
        st.write(f"**90th percentile:** {bright_90_pct:.2f}% bright, max region: {max_region_90:.0f}px, regions: {len(filtered_90)}")
        st.write(f"**95th percentile:** {bright_95_pct:.2f}% bright, max region: {max_region_95:.0f}px, regions: {len(filtered_95)}")
        st.write("---")

        if tumor_detected:
            st.error("🚨 **TUMOR DETECTED**")
            st.write(f"**Confidence:** {confidence}")

            vis = img_array.copy()
            tumor_mask = np.zeros_like(gray)
            overlay = np.zeros_like(img_array)

            for c in filtered_85:
                cv2.drawContours(vis, [c], -1, (255, 0, 0), 2)
                cv2.fillPoly(tumor_mask, [c], 255)

            for c in filtered_90:
                cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)

            overlay[:, :, 0] = tumor_mask
            seg_overlay = cv2.addWeighted(img_array, 0.7, overlay, 0.3, 0)

            st.subheader("🧠 Tumor Detection & Segmentation:")
            col1, col2 = st.columns(2)
            with col1:
                st.image(resize_for_display(vis), caption="Contours: Red=85th, Green=90th", use_container_width=True)
            with col2:
                st.image(resize_for_display(seg_overlay), caption="Tumor Segmentation Overlay", use_container_width=True)
        else:
            st.success("✅ **NO TUMOR DETECTED**")
            st.write("**Confidence:** No significant abnormal bright regions found")

        with st.expander("🔧 Technical Analysis"):
            st.write(f"**Brain area:** {brain_area:.0f} pixels")
            st.write(f"**Thresholds:** 85th={threshold_85:.1f}, 90th={threshold_90:.1f}, 95th={threshold_95:.1f}")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(brain_mask, caption="Brain Mask", use_container_width=True)
            with col2:
                bright_90_view = np.zeros_like(gray)
                bright_90_view[bright_mask_90] = 255
                st.image(bright_90_view, caption="90th Bright Mask", use_container_width=True)
            with col3:
                bright_95_view = np.zeros_like(gray)
                bright_95_view[bright_mask_95] = 255
                st.image(bright_95_view, caption="95th Bright Mask", use_container_width=True)
    else:
        st.error("❌ Could not detect brain region. Try a clearer MRI scan.")

st.write("---")
st.caption("📌 This tool provides visual analysis only. Always consult a radiologist or doctor for medical evaluation.")
