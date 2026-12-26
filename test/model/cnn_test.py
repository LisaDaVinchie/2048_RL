import unittest
from pathlib import Path
import json
from tempfile import NamedTemporaryFile

import torch as th

from model.cnn import ConvolutionalModel

REPO_ROOT = Path(__file__).resolve().parents[2]

class TestCNNModel(unittest.TestCase):

    def setUp(self):
        """Create a temporary JSON file with reward parameters."""
        self.model_params = {
            "CNN_model": {
                "middle_channels": [64, 64, 64, 128],
                "kernel_sizes": [3, 4, 3],
                "padding": [1, 1, 1]
            },
            "agent":{
                "action_size": 4,
                "grid_size": 4,
                "n_channels": 12
            }      
        }
        
        
        # Create a temporary file
        self.temp_json = NamedTemporaryFile(delete=False, mode='w')
        json.dump(self.model_params, self.temp_json)
        self.temp_json.close()  # Close the file to ensure it's written and available
        self.params_path = Path(self.temp_json.name).resolve()  # Use absolute path
        
        self.model = ConvolutionalModel(params_path=self.params_path)

        self.batch_size = 10
        possible_values = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        self.input_tensor = th.zeros((self.batch_size,1, self.model.grid_size, self.model.grid_size))
        for i in range(self.batch_size):
            self.input_tensor[i, 0, :, :] = th.tensor([[possible_values[i % len(possible_values)] for _ in range(self.model.grid_size)] for _ in range(self.model.grid_size)])
        
    
    def tearDown(self):
        """Delete the temporary JSON file after tests."""
        Path(self.temp_json.name).unlink()
        
    def test_model_initialization(self):
        """Test if the model initializes correctly"""
        # Test if the model initializes correctly
        
        # Check if the model has the correct attributes
        self.assertEqual(self.model.grid_size, 4)
        self.assertEqual(self.model.action_size, 4)
        self.assertEqual(self.model.n_channels, 12)
        self.assertEqual(self.model.middle_channels, [64, 64, 64, 128])
        self.assertEqual(self.model.kernel_sizes, [3, 4, 3])
        self.assertEqual(self.model.padding, [1, 1, 1])
        
    def test_forward_pass(self):
        """Test if the forward pass of the model works correctly"""
        # Test the forward pass of the model
        output = self.model(self.input_tensor)
        
        # Check if the output shape is correct
        self.assertEqual(output.shape, (self.batch_size, self.model.action_size))
        
    def test_invalid_kernel_size(self):
        # Test if the model raises an error for invalid kernel sizes
        self.model = ConvolutionalModel(params_path=self.params_path)
        with self.assertRaises(ValueError):
            ConvolutionalModel(
                params_path=self.params_path,
                grid_size=self.model.grid_size,
                action_size=self.model.action_size,
                middle_channels=self.model.middle_channels,
                kernel_sizes=(10, 10, 10),  # Invalid kernel sizes
                padding=self.model.padding
            )

    def test_number_of_layers_follows_the_config(self):
        """Test a model with two convolutions instead of three"""
        model = ConvolutionalModel(
            self.params_path, middle_channels=(8, 6, 10), kernel_sizes=(3, 3), padding=(1, 1)
        )
        self.assertEqual(model.conv_block.n_layers, 2)
        self.assertEqual(model(self.input_tensor).shape, (self.batch_size, 4))

    def test_loads_the_published_weights(self):
        """Weights saved before the convolutions were grouped in a block must still load"""
        weights = th.load(REPO_ROOT / "data/weights/weights_171.pth", map_location="cpu")
        model = ConvolutionalModel(REPO_ROOT / "src/params.json")
        model.load_state_dict(weights)
        self.assertTrue(th.equal(model.conv_block.conv2.weight, weights["conv2.weight"]))
        # What the model saves now can be loaded back
        ConvolutionalModel(REPO_ROOT / "src/params.json").load_state_dict(model.state_dict())

if __name__ == "__main__":
    unittest.main()
