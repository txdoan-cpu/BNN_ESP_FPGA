# BNN_ESP_FPGA

Design and Hardware Acceleration of Binary Neural Networks on ESP32 and FPGA Platforms

## BNN trên ESP32 và FPGA

Dự án hướng tới nhận dạng chữ số viết tay bằng mạng nơ-ron nhị phân (BNN), với quy trình từ xử lý ảnh và huấn luyện đến triển khai trên ESP8266, ESP32 và FPGA.

## Cấu trúc

```text
dataset/                 Dữ liệu MNIST và chữ viết tay tự thu thập
preprocessing/            Chụp ảnh, xử lý ảnh và truyền dữ liệu nối tiếp
training/                 Định nghĩa, huấn luyện, đánh giá và xuất mô hình
exported_model/           Trọng số và cấu hình dùng trên thiết bị
ESP8266/                  Firmware và thư viện BNN cho ESP8266
ESP32/                    Firmware và mã BNN cho ESP32
FPGA/                     Mô-đun Verilog và testbench
experiments/               Kết quả accuracy, latency và memory dạng CSV
```

## Bắt đầu

1. Cài Python 3.10 trở lên và Git.
2. Tạo môi trường ảo: `python -m venv .venv`
3. Kích hoạt môi trường, sau đó cài thư viện theo `requirements.txt` (sẽ bổ sung khi chốt framework và phần cứng camera).
4. Đưa dữ liệu vào `dataset/`, huấn luyện bằng `training/train.py`, rồi xuất trọng số bằng `training/export_model.py`.
5. Mở firmware tương ứng trong Arduino IDE hoặc PlatformIO. Các mã nguồn hiện tại là khung ban đầu và chưa có phần triển khai.

## Theo dõi dữ liệu bằng DagsHub và DVC

Khởi tạo Git nếu repo chưa có `.git`, tạo repository trên GitHub, rồi tạo/import repository cùng tên trên DagsHub. Liên kết GitHub trong phần cài đặt DagsHub nếu muốn đồng bộ mã nguồn. Cấu hình DVC remote cục bộ bằng thông tin ở trang **Remote → Data → DVC** của repository. Không đưa token hay mật khẩu vào Git.

Ví dụ với DagsHub Storage (thay `<owner>` và `<repo>` bằng giá trị thật):

```bash
git init
git add .
git commit -m "Initial project structure"
pip install 'dvc[s3]'
dvc init
dvc remote add --local origin https://dagshub.com/<owner>/<repo>.dvc
dvc remote modify --local origin auth basic
dvc remote modify --local origin user <owner>
dvc remote modify --local origin ask_password true
```

Khi dữ liệu đã được thêm vào các thư mục dataset và DVC đã khởi tạo, theo dõi dữ liệu rồi đẩy lên remote:

```bash
dvc add dataset/MNIST
dvc add dataset/Custom_Handwriting
git add dataset/*.dvc .gitignore
git commit -m "Track datasets with DVC"
dvc push
```

Khi clone dự án, cài DVC, chạy `dvc pull` để lấy dữ liệu. Chi tiết thiết lập tùy cấu hình DVC Storage của repo, hãy ưu tiên các lệnh DagsHub hiển thị cho repo của bạn.

## GitHub

Workflow trong `.github/workflows/python.yml` kiểm tra cú pháp Python khi có push hoặc pull request. Dùng GitHub **Add file → Create new file** hoặc `git remote add origin ...` để liên kết repository sau khi tạo repo GitHub.

## Kết quả thí nghiệm

Các file trong `experiments/` lưu số liệu dạng CSV. Nên ghi rõ tên phiên bản mô hình, tập đánh giá, board, tần số xung và cách đo latency để so sánh có ý nghĩa.

## Giấy phép

Chưa chọn giấy phép. Hãy thêm `LICENSE` trước khi công bố nếu muốn quy định cách người khác sử dụng mã nguồn.
