"""Huấn luyện hồi quy tuyến tính trên dữ liệu giả để kiểm tra GPU."""
import torch

if not torch.cuda.is_available():
    raise SystemExit("Không thấy GPU. Kiểm tra Slurm và bản PyTorch hỗ trợ CUDA.")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
torch.manual_seed(42)
x = torch.randn(4096, 1, device="cuda")
y = 3 * x + 2
model = torch.nn.Linear(1, 1).cuda()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(1, 51):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    if epoch == 1 or epoch % 10 == 0:
        print(f"Epoch {epoch:02d} | loss = {loss.item():.8f}")

print(f"y = {model.weight.item():.4f}x + {model.bias.item():.4f}")
