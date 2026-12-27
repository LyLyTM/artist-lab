# artist-lab

Mô hình exact nhỏ của **regularizer gia tốc quỹ đạo** trong khôi phục
video mờ chuyển động, lấy cảm hứng từ abstract của ARTIST
(arXiv:2612.41152, nộp 24/12/2026): regularizer TV ưu tiên vật thể nhảy
hoặc biến mất giữa các frame; phạt độ cong mặt đẳng trị không-thời gian
chỉ khôi phục chuyển động liên tục khi vật thể dịch chuyển ít hơn kích
thước của chính nó giữa hai frame — giới hạn được tác giả truy về cách
rời rạc hoá độ cong; phạt gia tốc của quỹ đạo tường minh bỏ giới hạn
này, với flow thuận/nghịch ghép bằng số hạng nhất quán.

Lab này **không tái lập** mô hình sinh, siêu phân giải x4/x8 hay số liệu
của bài báo (chỉ đọc abstract). Nó hình thức hoá chính cơ chế trong số
học hữu tỉ exact (`Fraction`, thư viện chuẩn thuần):

- **Vật thể 1D** kích thước nguyên `s`, vị trí nguyên `x_t` hoặc vắng
  mặt (`None`). Camera phơi sáng dài: mỗi frame quan sát là occupancy
  trung bình trên cửa sổ `E` frame sắc liên tiếp.
- **Khôi phục bằng DP exact** trạng thái `(x_{t-1}, x_t)`, tối thiểu
  `L1 dữ liệu + λ · prior`, đếm exact số nghiệm tối ưu và khoảng lỗi vị
  trí trên toàn bộ DAG tối ưu. Ba prior:
  - `tv`: `Σ|x_{t+1} − x_t|` (biến mất/xuất hiện tốn `s`);
  - `curv`: `Σ|x_{t+1} − 2x_t + x_{t-1}|` nhưng một số hạng chỉ
    *nhìn thấy* khi cả hai bước kề đều nhỏ hơn `s` — độ cong rời rạc
    cần support chồng lấp để tương ứng; bước `≥ s` thì số hạng mù (0);
  - `accel`: cùng số hạng bậc hai nhưng luôn tính (quỹ đạo tường minh).
- **Ngưỡng λ\* exact**: DP theo ngân sách prior cho λ mà tại đó quỹ đạo
  thật ngừng tối ưu; **hai vật thể** xuyên qua nhau vs nảy lại; **flow
  thuận/nghịch** ghép nhất quán.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.run               # 10 bảng exact (~70 giây)
```

## Phát hiện chính (exact, trong mô hình này)

1. **TV làm vật thể biến mất, độ cong mù, gia tốc duy nhất đúng.**
   Vật thể nhanh chuẩn (`s=2, v=3 > s, T=6, E=2`): TV khôi phục đúng
   khi `λ ≤ 1/4`, tại `λ=1/2` có 9 nghiệm tối ưu (họ biến mất một
   phần, lỗi 4/3..7/3), `λ ≥ 1` nghiệm duy nhất là **vắng mặt mọi
   frame**. Độ cong có đúng **8 nghiệm tối ưu ở mọi λ** — hoán đổi hai
   vị trí trong mỗi cửa sổ phơi sáng (`2^3`), lỗi tới 3 — vì mọi bước
   đều `≥ s` nên prior mù hoàn toàn. Gia tốc khôi phục duy nhất đúng ở
   mọi λ (quỹ đạo vận tốc hằng có prior 0 và dữ liệu 0).
2. **Ngưỡng độ cong trong mô hình phơi sáng cặp là `3v < s`, không phải
   `v < s`.** Hoán đổi trong cửa sổ tạo bước nhảy `3v` ở biên cửa sổ;
   độ cong chỉ thấy nó khi `3v < s`. Quét `s=1..4, v=0..2s, λ=1/2`:
   độ cong duy nhất đúng chỉ ở `v=0` và `(s,v)=(4,1)`; `(3,1)` còn 2
   nghiệm; mọi ca còn lại 8 nghiệm. Gia tốc duy nhất đúng toàn bộ
   lưới; TV mất quỹ đạo thật đúng khi `v > s` tại `λ=1/2`.
3. **Ngưỡng λ\* của TV có ba chế độ.** λ\* exact (DP ngân sách prior)
   bị chặn trên bởi 1 khi `v` nhỏ (đối thủ "đứng rồi nhảy" thắng
   trước), bằng bound biến mất `3s/(5v)` ở vùng giữa, và **thấp hơn**
   bound biến mất khi `v` lớn vì đối thủ biến mất một phần thắng sớm
   hơn: `s=2, v=3` cho λ\*=4/11 ≈ 0,364 < 0,4. Quỹ đạo vận tốc hằng có
   prior độ cong/gia tốc bằng 0 nên không bao giờ thua ở bất kỳ λ nào —
   độ cong chỉ hoà (mơ hồ), không sai; TV thì sai hẳn.
4. **Census 63 cấu hình/prior** (`s∈{1,2,3}, v=0..6, λ∈{1/10,1/2,2}`):
   gia tốc duy nhất đúng **63/63**; độ cong duy nhất 9/63, hoà 54/63,
   thua 0/63; TV duy nhất 30/63, **thua 33/63**.
5. **Phơi sáng dài nhân mơ hồ giai thừa cho độ cong.** `v=2, s=2, T=6`:
   số nghiệm tối ưu độ cong là 12 (`E=1`, gồm cả phương án vắng mặt),
   8 (`E=2`), **36 = (3!)²** (`E=3`, hoán vị trong cửa sổ); gia tốc
   duy nhất đúng cả ba; TV sai ngay cả ở `E=1` (frame sắc, dữ liệu
   exact vẫn bị co bước, lỗi 1/3) và biến mất ở `E=3`.
6. **Prior gia tốc có thiên lệch khi quỹ đạo thật tăng tốc.**
   Quỹ đạo `[0,1,3,6,10,15]` (prior gia tốc thật = 4): khôi phục duy
   nhất đúng tới `λ<1`, hoà 3 nghiệm tại `λ\*=1`, `λ≥2` bị duỗi thẳng
   thành vận tốc hằng `[0,2,4,6,8,10]` (lỗi 3/2). TV bỏ quỹ đạo thật
   từ `λ=1/4` (biến mất một frame), độ cong hoà 8 nghiệm mọi λ.
7. **Nhiễu quan sát: gia tốc bền, độ cong gãy.** Dịch chuyển khối lượng
   occupancy `ε` trong một frame quan sát (kể cả `ε=2`, gấp đôi khối
   lượng thật của một ô): gia tốc vẫn duy nhất đúng; độ cong từ `ε=1/2`
   không còn chứa quỹ đạo thật trong tập tối ưu (lỗi min 1/6); TV đã
   sai từ trước khi có nhiễu.
8. **Hai vật thể xuyên qua nhau vs nảy lại cho cùng quan sát mờ.**
   TV thích nảy lại (prior 8 < 12; 8 nghiệm tối ưu, lỗi 2..3), độ cong
   mù (cả hai prior 0; **576 nghiệm tối ưu**), gia tốc chọn xuyên qua
   (prior 0 < 8; đúng 2 nghiệm — chỉ còn mơ hồ hoán đổi nhãn, chuyển
   động khôi phục đúng).
9. **Aliasing một cửa sổ phơi sáng.** Vật thể điểm, `E=4`: histogram
   occupancy `(1,1,1,1)` có 24 quỹ đạo cùng một frame mờ; độ cong giữ
   cả 24, gia tốc rút còn 2 (cấp số cộng thuận/nghịch), TV tại `λ=1/2`
   chọn vắng mặt hoàn toàn.
10. **Nhất quán flow thuận/nghịch.** Census vận tốc phần tư + nhiễu ước
    lượng: làm tròn độc lập cho `|f+b|>0` ở 32/153 ca; chiếu ghép nhất
    quán giảm MSE vận tốc từ 13/102 xuống 23/306 (còn ~59%).

## English summary

Exact rational toy model of trajectory-acceleration regularization
(inspired by the ARTIST abstract, arXiv:2612.41152; the paper's model
and numbers are not reproduced). A 1-D object under long-exposure
(averaged-occupancy) observations is recovered by exact DP under TV,
discrete-curvature (blind when steps reach the object size), and
explicit-trajectory acceleration priors. Findings: TV makes fast
objects vanish above an exact lambda threshold (with stay-jump,
full-vanish, and partial-vanish regimes); curvature never loses the
truth but ties factorially many within-exposure permutations, with an
effective uniqueness threshold of 3v < s under pair exposure;
acceleration recovers uniquely in all 63 census configs, is robust to
large observation-mass shifts, resolves crossing-vs-bouncing up to
label swap, but straightens truly accelerating trajectories above
lambda* = 1. Forward/backward flow consistency coupling cuts velocity
MSE to ~59% in an exact census.

## Giấy phép

MIT — xem `LICENSE`.
