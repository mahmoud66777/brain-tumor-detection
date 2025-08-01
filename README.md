# 🧠 Brain Tumor Detection System

A computer vision-based brain tumor detection system using advanced image processing and heuristic analysis. This project provides real-time tumor detection from MRI brain scans with visual segmentation and confidence scoring.

## 🌟 Features

- **Real-time Detection**: Upload MRI scans and get instant tumor detection results
- **Visual Segmentation**: Color-coded tumor regions with overlay visualization
- **Multi-level Analysis**: Uses 85th, 90th, and 95th percentile brightness thresholds
- **Confidence Scoring**: Provides detection confidence levels (Low, Medium, High, Very High)
- **Debug Information**: Transparent analysis showing detection metrics
- **Shape Filtering**: Advanced contour analysis with circularity and brightness validation

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/brain-tumor-detection.git
   cd brain-tumor-detection
   ```

2. **Set up virtual environment**:
   
   **Windows:**
   ```bash
   setup.bat
   ```
   
   **Linux/Mac:**
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

3. **Activate virtual environment**:
   
   **Windows:**
   ```bash
   activate.bat
   ```
   
   **Linux/Mac:**
   ```bash
   source activate.sh
   ```

4. **Run the application**:
   ```bash
   streamlit run app_fixed.py
   ```
   
   Or use the startup scripts:
   
   **Windows:**
   ```bash
   start_fixed_app.bat
   ```
   
   **PowerShell:**
   ```bash
   .\start_fixed_app.ps1
   ```

## 📁 Project Structure

```
brain-tumor-detection/
├── app_fixed.py              # Main Streamlit application (recommended)
├── app.py                    # Alternative app with shape filtering
├── requirements.txt          # Python dependencies
├── setup.bat/.sh            # Environment setup scripts
├── activate.bat/.sh         # Environment activation scripts
├── start_fixed_app.bat/.ps1 # App launcher scripts
├── brain_tumor_dataset/     # Training dataset
│   ├── yes/                 # Tumor-positive scans
│   └── no/                  # Tumor-negative scans
├── diagnose_data.py         # Dataset analysis utility
├── preprocess_*.py          # Data preprocessing scripts
├── train_*.py              # Model training scripts
└── README.md               # This file
```

## 🔍 How It Works

### Detection Algorithm

The system uses a sophisticated computer vision approach:

1. **Brain Tissue Extraction**: Uses Otsu thresholding to isolate brain tissue
2. **Morphological Processing**: Cleans up the brain mask with opening/closing operations
3. **Multi-level Thresholding**: Applies 85th, 90th, and 95th percentile brightness thresholds
4. **Region Analysis**: Identifies bright regions that could indicate tumors
5. **Shape Validation**: Filters regions based on circularity and size criteria
6. **Confidence Scoring**: Assigns confidence levels based on region characteristics

### Key Parameters

- **Minimum Region Size**: 50 pixels
- **Brightness Thresholds**: 50, 70, 90 (for different percentile levels)
- **Edge Exclusion**: Minimal (preserves edge tumors)
- **Circularity Filter**: Minimum 0.3 (in shape-filtering version)

## 📊 Performance

- **Balanced Sensitivity**: Detects obvious tumors while minimizing false positives
- **Real-time Processing**: Instant analysis of uploaded images
- **Visual Feedback**: Clear segmentation overlays for medical review
- **Debug Transparency**: Full visibility into detection metrics

## 🛠️ Applications

- **app_fixed.py**: Optimized for balanced tumor detection with minimal false positives
- **app.py**: Enhanced version with additional shape filtering and circularity analysis

Choose `app_fixed.py` for most use cases as it provides the best balance of sensitivity and specificity.

## 📚 Dataset

The project includes a brain tumor dataset with:
- **Positive cases**: MRI scans with confirmed tumors
- **Negative cases**: Normal brain MRI scans
- **Format**: JPG/PNG images organized in yes/no folders

## 🧪 Testing

Test the system with your own MRI scans:
1. Launch the application
2. Upload a brain MRI scan (JPG/PNG format)
3. Review the detection results and segmentation
4. Check debug information for analysis transparency

## 🔧 Customization

### Adjusting Sensitivity

Modify detection thresholds in the main application files:
- **Region size thresholds**: Change minimum pixel counts
- **Brightness thresholds**: Adjust percentile cutoffs
- **Confidence levels**: Modify detection logic conditions

### Adding Features

The modular design allows easy extension:
- Add new image preprocessing steps
- Implement additional shape analysis
- Integrate with medical imaging standards (DICOM)

## 📝 Dependencies

- **streamlit**: Web application framework
- **opencv-python**: Computer vision processing
- **numpy**: Numerical computations
- **pillow**: Image handling
- **pandas**: Data manipulation (for training scripts)

## ⚠️ Medical Disclaimer

This tool is for educational and research purposes only. It is not a medical device and should not be used for actual medical diagnosis. Always consult qualified medical professionals for health-related decisions.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Brain tumor dataset contributors
- OpenCV community for computer vision tools
- Streamlit team for the web framework
- Medical imaging research community

---

**Note**: This system uses heuristic computer vision methods rather than deep learning to ensure transparency and interpretability in medical applications.
