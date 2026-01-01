import torch
import sys
import os

# Thêm path để load module
sys.path.append('/kaggle/working/Ex_2')

from dataloader import Vocab
from sequence_labeling import TransformerModel
from main import Config

def run_test():
    # 1. Load Vocab
    try:
        vocab = Vocab(Config.TRAIN_PATH, min_freq=Config.MIN_FREQ)
    except Exception as e:
        print(f"Lỗi khởi tạo Vocab: {e}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Init Model
    model = TransformerModel(
        d_model=Config.D_MODEL, head=Config.N_HEAD, n_layers=Config.N_LAYERS,
        d_ff=Config.D_FF, dropout=Config.DROPOUT, vocab=vocab
    ).to(device)
    
    # 3. Load Weights
    if os.path.exists(Config.SAVE_PATH):
        model.load_state_dict(torch.load(Config.SAVE_PATH, map_location=device))
        print("Đã load model thành công.")
    else:
        print("Chưa có file weights. Model chạy random.")
        
    model.eval()
    
    # 4. Predict
    sentences = [
        "Bệnh nhân số 17 trú tại Hà Nội dương tính với Covid-19 .",
        "Bộ Y tế khuyến cáo người dân đeo khẩu trang ."
    ]
    
    print("\n=== KẾT QUẢ DỰ ĐOÁN ===")
    for sent in sentences:
        tokens = sent.split()
        input_ids = vocab.encode_tokens(tokens).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits, _ = model(input_ids)
            preds = torch.argmax(logits, dim=-1).squeeze(0).cpu().numpy()
            
        res = []
        for t, p in zip(tokens, preds):
            tag = vocab.idx2tag.get(p, "O")
            if tag != "O": # Chỉ in tag khác O cho gọn
                res.append(f"{t}({tag})")
            else:
                res.append(t)
        print(" ".join(res))

if __name__ == "__main__":
    run_test()
