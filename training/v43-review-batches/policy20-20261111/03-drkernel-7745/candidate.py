import torch
import torch.nn.functional as F
from tritonclient.http import InferenceServerClient

class ModelNew(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size_3d=(3, 3, 3),
        stride_3d=1,
        padding_3d=1,
        kernel_size_1d=3,
        stride_1d=1,
        padding_1d=1,
        triton_url='localhost:8000',
    ):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size_3d = kernel_size_3d
        self.stride_3d = stride_3d
        self.padding_3d = padding_3d
        self.kernel_size_1d = kernel_size_1d
        self.stride_1d = stride_1d
        self.padding_1d = padding_1d
        self.triton_url = triton_url

    def forward(self, x):
        # Return the tensor as it needs to be sent over`.
        # Assume welding_pytorch_model_and_triton() has been called previously freezing pytorch graph 
        # and loading model into triton server
        
        input_name = "input.tensor"
        output_name = "output.tensor"

        client = InferenceServerClient(url=self.triton_url)
        inputs = []
        outputs = []

        # Create the input tensor and add to list of inputs
        input_data = x.detach().cpu().numpy()
        
        inputs.append(infer_python.InferInput(input_name, list(x.shape), "FP32"))
        inputs[0].set_data_from_numpy(input_data)

        # Optionally prepare the output tensor shape based on known sizes
        prompts_shape = list(x.shape[:-2]) + [
            self.xy_out_size[out]
        ]
        outputs.append(infer_python.InferRequestedOutput(output_name))

        # Perform the inference request to Triton server
        response = client.run(None, inputs, outputs)

        # Get the result from Triton
        predicted_ids = np.array(response.as_list()[0],
                               dtype=np.float32).reshape(prompts_shape)
                
        return predicted_ids


# Khởi tạo ModelNew và gọi hàm welding_pytorch_model_and_triton() để đóng gói mô hình PyTorch và tải vào CUDA/Triton
if __name__ == '__main__':
    model_new = ModelNew(in_channels=in_channels, out_channels=out_channels, kernel_size_3d=kernel_size_3d, stride_3d=stride_3d, padding_3d=padding_3d, kernel_size_1d=kernel_size_1d, stride_1d=stride_1d, padding_1d=padding_1d)
    
    # Call the get_inputs function to create sample input
    inputs = get_inputs()

    # Pass the input through the model
    output = model_new(inputs[0])
    
    print("Output tensor shape:", output.shape)
