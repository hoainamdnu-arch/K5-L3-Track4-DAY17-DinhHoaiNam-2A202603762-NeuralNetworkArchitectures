# Báo cáo Day 17 · MLP, CNN và cải tiến chịu dịch ảnh

Tất cả số liệu lấy từ `results.csv` (55.000 ảnh train, 2 epoch, CPU). Accuracy tính theo %.

## 1. MLP và CNN: tham số và val_acc

| Model | Tham số | val_acc (3 seed) | test_acc |
|---|---|---|---|
| raw_mlp | 50.890 | 95.23 ± 0.41 | 95.83 |
| cnn w8-flatten | 9.098 | 98.11 ± 0.15 | 98.46 |

CNN có ít tham số hơn MLP khoảng 5,6 lần nhưng val_acc cao hơn khoảng 2,9 điểm. Lý do là weight sharing. Cùng một kernel 3×3 (chỉ 9 trọng số cho mỗi kênh) được nhân với mọi ô ảnh, nên một nét như cạnh hay góc chỉ cần học một lần và nhận ra ở mọi vị trí. MLP phải học riêng trọng số cho từng pixel trong số 784 pixel, tốn tham số hơn và không tận dụng được cấu trúc không gian. Trong `conv2d`, `unfold` cắt ảnh thành các cột 3×3, rồi một phép nhân ma trận áp cùng kernel lên mọi cột.

## 2. Xáo pixel (seed 0)

| Model | Ảnh gốc val / test | Ảnh xáo val / test | Thay đổi val |
|---|---|---|---|
| raw_mlp | 94.82 / 95.52 | 95.28 / 95.86 | +0.46 |
| cnn | 98.22 / 98.45 | 94.62 / 94.96 | −3.60 |

MLP không bị ảnh hưởng (còn nhỉnh hơn 0,46 điểm, nằm trong khoảng dao động giữa các seed ±0,41). Phép xáo chỉ đổi thứ tự các hàng của W1, và MLP coi mỗi pixel là một đặc trưng độc lập nên không dùng quan hệ láng giềng. CNN giảm 3,6 điểm vì kernel 3×3 giả định các pixel gần nhau trong ảnh có liên hệ với nhau (nét, cạnh). Xáo pixel phá giả định đó, nên CNN mất lợi thế và chỉ còn ngang MLP.

## 3. Các thay đổi ở seed 0

Ngưỡng chọn: val_acc ≥ 98.22 − 0.5 = 97.72 (CNN gốc seed 0, val_acc = 0,9822).

| Cấu hình | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---|---|---|---|---|
| cnn w8-flatten (gốc) | 98.22 | 61.24 | 9.098 | 0.491 | 20.1 | – |
| cnn `--augment 2` | 97.92 | **91.52** | 9.098 | 0.378 | 19.2 | có |
| cnn `--bn` | 98.16 | 63.54 | 9.146 | 0.566 | 22.4 | có |
| cnn `--head gap` | 66.32 | 64.82 | 1.418 | 0.403 | 18.4 | không |
| lstm (kiến trúc khác) | 96.84 | 50.08 | 24.714 | 0.496 | 8.8 | không |

Với `--head gap`, trung bình toàn bản đồ làm mất thông tin vị trí và chỉ có 1.418 tham số, nên chỉ đạt 66%. LSTM đọc từng hàng, nhiều tham số hơn CNN 2,7 lần mà val_acc thấp hơn 1,4 điểm. LSTM train nhanh hơn (8,8 s so với 20,1 s) và độ trễ ngang CNN, nhưng bị dịch ảnh làm hỏng nặng (val_shift4 50%). Đánh đổi là LSTM không có tính bất biến tịnh tiến, còn CNN thì có một phần. Chỉ augmentation và BN đạt ngưỡng. Trong hai cấu hình đó, `--augment 2` có val_shift4 cao nhất (91.52 so với 63.54), nên chọn nó. Việc chọn chỉ dùng val, không dùng test.

## 4. Cấu hình chọn

**Model: CNN, config `w8-flatten-aug2` (`python train.py --model cnn --augment 2`).**

Lý do: giữ val_acc trong ngưỡng và tăng val_shift4 mạnh nhất (+30 điểm) mà không thêm tham số hay độ trễ.

| Chỉ số (3 seed, test) | CNN gốc | CNN + aug2 |
|---|---|---|
| val_acc | 98.11 ± 0.15 | 97.93 ± 0.06 |
| val_shift4 | 60.53 ± 1.16 | 90.41 ± 1.20 |
| test_acc | 98.46 ± 0.11 | 98.42 ± 0.16 |
| shift2_acc | 95.25 ± 0.71 | 97.76 ± 0.13 |
| shift4_acc | 63.00 ± 1.25 | 91.40 ± 1.03 |

Trên ảnh gốc, hai cấu hình chênh nhau 0,04 điểm test, nhỏ hơn độ lệch chuẩn, nên chưa kết luận được cái nào hơn. Với ảnh dịch 4 pixel, aug2 hơn khoảng 28 điểm, lớn hơn nhiều lần độ lệch chuẩn. Mỗi seed đều theo cùng xu hướng.

**Rủi ro còn lại:** augmentation chỉ dạy mô hình dịch tối đa 2 pixel. Ở dịch 4 pixel vẫn mất khoảng 7 điểm (91,4% so với 98,4%), và mô hình chưa được kiểm với các biến đổi khác như xoay, co giãn, nét đậm nhạt hay nền nhiễu. Ngoài ra chỉ train 2 epoch và chỉ 3 seed, và MNIST sạch hơn dữ liệu thực tế, nên nếu triển khai thật cần kiểm trên dữ liệu thực.

## Bonus · Diffusion (U-Net tí hon, 3 epoch)

Đã hoàn thành TODO-A `attention()`, D1 `q_sample()` và D2 `diffusion_loss()`. `tests/test_extra.py` qua 3 test attention và 2 test diffusion (hai test Mamba báo FAIL vì không làm TODO-M). Chạy `python diffuse.py --epochs 3` với 349.633 tham số, T = 200, loss cuối 0.0361, train 42.4 s. Số đo ở `diffusion.csv`, ảnh ở `samples_200.png`, `samples_20.png`, `samples_5.png`. Lần chạy dùng GPU CUDA.

| Số lần gọi mạng | Thời gian sinh 64 ảnh | ms mỗi lần gọi |
|---|---|---|
| 200 | 0.82 s | 4.1 |
| 20 | 0.08 s | 3.8 |
| 5 | 0.02 s | 3.9 |

Thời gian mỗi lần gọi mạng gần như không đổi (khoảng 4 ms), nên thời gian sinh ảnh tỉ lệ thuận với số lần gọi: 200 lần chậm hơn 5 lần khoảng 40 lần. Về chất lượng, ảnh 200 bước có một số chữ số nhận ra được nhưng nhiều ảnh vẫn méo, còn ảnh 5 bước mờ, nét đứt và lẫn nhiều nhiễu. Giảm số bước đổi chất lượng lấy tốc độ. Lưu ý `seconds_for_64` chỉ làm tròn đến 0,01 s nên số 0.02 s ở 5 lần gọi khá thô; kết luận dựa chủ yếu vào ms mỗi lần gọi và xu hướng giữa ba mức.
