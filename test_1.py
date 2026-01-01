import torch
import os
from Ex_1.vocab import Vocabulary
from Ex_1.classification import TransformerModel

# Cấu hình giả định dựa trên main.py của bạn
class TestConfig:
    MODEL_PATH = "/kaggle/working/transformer_base.pth"
    TRAIN_DATA = "/kaggle/working/data/train.json"
    RESULT_FILE = "results/ex_1"

def run_experiment():
    # Tạo thư mục results nếu chưa có
    os.makedirs("results", exist_ok=True)
    
    # 1. Load Vocab (cần thiết để map index)
    vocab = Vocabulary(TestConfig.TRAIN_DATA)
    
    # 2. Khởi tạo Model (Thông số phải khớp với Config trong main.py)
    model = TransformerModel(
        d_model=256, head=4, n_layers=2, d_ff=1024, dropout=0.2, vocab=vocab
    )
    
    # 3. Load trọng số đã train
    if os.path.exists(TestConfig.MODEL_PATH):
        model.load_state_dict(torch.load(TestConfig.MODEL_PATH))
        print(f"Loaded model from {TestConfig.MODEL_PATH}")
    else:
        print("Warning: Model weight file not found. Running with random weights.")

    model.eval()
    
    # 4. Các câu thực nghiệm
    sentences = [
        "Sản phẩm này dùng rất tốt, tôi rất hài lòng.",
        "Giao hàng quá chậm, đóng gói sơ sài.",
        "Chất lượng bình thường, không quá đặc sắc.",
        "Thái độ nhân viên phục vụ rất kém."
    ]

    # 5. Thực hiện dự đoán và ghi vào file results/ex_1
    with open(TestConfig.RESULT_FILE, "a", encoding="utf-8") as f:
        f.write("\n--- EXPERIMENT RESULTS ---\n")
        for sent in sentences:
            # Tokenize đơn giản (theo logic vocab của bạn)
            tokens = sent.lower().split()
            ids = [vocab.word2idx.get(t, vocab.word2idx['<unk>']) for t in tokens]
            input_tensor = torch.LongTensor(ids).unsqueeze(0)
            
            with torch.no_grad():
                logits, _ = model(input_tensor)
                pred_idx = torch.argmax(logits, dim=1).item()
                label = vocab.idx2label[pred_idx]
            
            result_str = f"Text: {sent} | Predicted: {label}\n"
            print(result_str.strip())
            f.write(result_str)
        f.write("-" * 30 + "\n")

if __name__ == "__main__":
    run_experiment()
