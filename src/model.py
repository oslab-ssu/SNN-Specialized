import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class RepeatedDNNSNNModel(nn.Module):
    def __init__(self, num_steps=10):
        super().__init__()

        self.num_steps = num_steps

        spike_grad = surrogate.fast_sigmoid()

        self.dnn1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.snn1_fc = nn.Linear(16 * 14 * 14, 64)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        self.dnn2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.snn2_fc = nn.Linear(32, 10)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        self.spike_count1 = 0
        self.neuron_count1 = 0
        self.mem_sum1 = 0
        self.mem_steps1 = 0

        self.spike_count2 = 0
        self.neuron_count2 = 0
        self.mem_sum2 = 0
        self.mem_steps2 = 0

        self.synops1 = 0
        self.synops2 = 0

    def forward(self, x):
        batch_size = x.size(0)

        dnn1_out = self.dnn1(x)
        dnn1_flat = dnn1_out.view(batch_size, -1)
        snn1_input = self.snn1_fc(dnn1_flat)

        mem1 = self.lif1.init_leaky()
        spk1_recording = []
        total_spk1 = torch.zeros_like(snn1_input)

        for step in range(self.num_steps):
            spk1, mem1 = self.lif1(snn1_input, mem1)
            spk1_recording.append(spk1)

            self.spike_count1 += spk1.sum().item()
            self.neuron_count1 += spk1.numel()

            self.mem_sum1 += mem1.mean().item()
            self.mem_steps1 += 1

            self.synops1 += spk1.sum().item() * 64

        for neuron_id, spike_count in enumerate(total_spk1[0]):
            print(f"Neuron {neuron_id:2d}: {int(spike_count)}")
        print()

        values, indices = torch.topk(total_spk1[0], k=10)

        print("=== Top 10 Active Neurons ===")
        for rank, (idx, val) in enumerate(zip(indices, values), start=1):
            print(
                f"{rank:2d}. Neuron {idx.item():2d} "
                f"-> {int(val.item())} spikes"
            )
        print()

        snn2_input_series = []

        for step in range(self.num_steps):
            current_spk1 = spk1_recording[step]

            dnn2_out = self.dnn2(current_spk1)
            snn2_in = self.snn2_fc(dnn2_out)

            snn2_input_series.append(snn2_in)

        mem2 = self.lif2.init_leaky()
        spk2_recording = []

        for step in range(self.num_steps):
            spk2, mem2 = self.lif2(snn2_input_series[step], mem2)

            spk2_recording.append(spk2)

            self.spike_count2 += spk2.sum().item()
            self.neuron_count2 += spk2.numel()

            self.mem_sum2 += mem2.mean().item()
            self.mem_steps2 += 1

            self.synops2 += spk2.sum().item() * 10

        spk2_recording = torch.stack(spk2_recording)
        output_spikes = spk2_recording.sum(dim=0)

        return output_spikes

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mock_images = torch.randn(4, 1, 28, 28).to(device)
    mock_targets = torch.randint(0, 10, (4,)).to(device)

    model = RepeatedDNNSNNModel(num_steps=10).to(device)

    criterion = nn.CrossEntropyLoss()

    print(f"--- 실행 시작 ({device}) ---")

    outputs = model(mock_images)

    loss = criterion(outputs, mock_targets)

    loss.backward()

    print("--- 실행 완료 ---")
    print("최종 출력 텐서 크기:", outputs.shape)

    print(
        f"SNN1 Spike Rate: "
        f"{model.spike_count1 / model.neuron_count1:.4f}"
    )

    print(
        f"SNN1 Avg Membrane: "
        f"{model.mem_sum1 / model.mem_steps1:.4f}"
    )

    print(
        f"SNN1 SynOps: "
        f"{model.synops1:.0f}"
    )

    print()

    print(
        f"SNN2 Spike Rate: "
        f"{model.spike_count2 / model.neuron_count2:.4f}"
    )

    print(
        f"SNN2 Avg Membrane: "
        f"{model.mem_sum2 / model.mem_steps2:.4f}"
    )

    print(
        f"SNN2 SynOps: "
        f"{model.synops2:.0f}"
    )
