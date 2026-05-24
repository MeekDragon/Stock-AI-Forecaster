import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Dict, Any, Optional

class StockFusionDataset(Dataset):
    """
    Custom PyTorch Dataset for fusing quantitative technical indicator time-series 
    with qualitative context/sentiment vectors from RAG.
    """
    def __init__(self, 
                 df: pd.DataFrame, 
                 qualitative_vector: np.ndarray, 
                 feature_cols: List[str], 
                 target_col: str = 'close', 
                 window_size: int = 30, 
                 prediction_horizon: int = 12):
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        
        # Extract features and targets
        self.raw_features = df[feature_cols].values
        self.raw_target = df[target_col].values
        
        # Scalers
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Fit and transform
        self.scaled_features = self.feature_scaler.fit_transform(self.raw_features)
        # Scaler for targets expects 2D array
        self.target_scaler.fit(self.raw_target.reshape(-1, 1))
        self.scaled_targets = self.target_scaler.transform(self.raw_target.reshape(-1, 1)).flatten()
        
        # Qualitative semantic features (from RAG)
        self.qualitative_vector = qualitative_vector
        
        # Build samples
        self.samples = []
        self._build_samples()

    def _build_samples(self):
        total_len = len(self.scaled_features)
        # We need at least window_size + prediction_horizon elements to form a training sample
        max_idx = total_len - self.window_size - self.prediction_horizon + 1
        
        for idx in range(max_idx):
            # Quantitative features window
            x_quant = self.scaled_features[idx : idx + self.window_size] # [window_size, num_features]
            
            # Replicate qualitative vector across all time-steps in the window and concatenate
            # qualitative_vector is [embedding_dim]
            x_qual = np.tile(self.qualitative_vector, (self.window_size, 1)) # [window_size, embedding_dim]
            
            # Fused feature representation
            x_fused = np.hstack([x_quant, x_qual]) # [window_size, num_features + embedding_dim]
            
            # Target is the next prediction_horizon close prices
            y = self.scaled_targets[idx + self.window_size : idx + self.window_size + self.prediction_horizon]
            
            self.samples.append((x_fused, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

class LSTMForecastingModel(nn.Module):
    """
    Deep Learning architecture optimized for Time-Series forecasting.
    Fuses quantitative indicators and qualitative embeddings to project 
    future price trajectories.
    """
    def __init__(self, 
                 input_dim: int, 
                 hidden_dim: int = 64, 
                 num_layers: int = 2, 
                 prediction_horizon: int = 12, 
                 dropout: float = 0.2):
        super(LSTMForecastingModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM Recurrent Layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Fully connected projection layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, prediction_horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape [batch_size, window_size, input_dim]
        """
        # Hidden and cell states initialization done automatically by PyTorch
        out, _ = self.lstm(x) # out shape: [batch_size, window_size, hidden_dim]
        
        # Take output of the last time step
        last_step_out = out[:, -1, :] # shape: [batch_size, hidden_dim]
        
        # Project to future prediction vector
        prediction = self.fc(last_step_out) # shape: [batch_size, prediction_horizon]
        return prediction

class ModelEngine:
    """
    Model coordinator that manages training, scaling, validation, 
    and multi-step forward inference.
    """
    def __init__(self, 
                 window_size: int = 30, 
                 prediction_horizon: int = 12, 
                 hidden_dim: int = 64, 
                 num_layers: int = 2, 
                 batch_size: int = 16, 
                 lr: float = 0.001, 
                 epochs: int = 20):
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        
        self.model: Optional[LSTMForecastingModel] = None
        self.dataset: Optional[StockFusionDataset] = None

    def train_model(self, 
                    df: pd.DataFrame, 
                    qualitative_vector: np.ndarray, 
                    feature_cols: List[str], 
                    target_col: str = 'close',
                    progress_callback=None) -> Dict[str, Any]:
        """
        Train the model on the fused dataset.
        
        Args:
            df: Historical dataframe with enriched indicators.
            qualitative_vector: Vector representation of RAG embeddings.
            feature_cols: Features to scale and feed.
            progress_callback: Callback to output progress logs to the Streamlit UI.
        """
        # Ensure we have enough data points
        min_required = self.window_size + self.prediction_horizon
        if len(df) < min_required:
            raise ValueError(f"Insufficient historical data size ({len(df)} rows). Need at least {min_required} rows for the current window size and prediction horizon configuration.")
            
        # Create dataset
        self.dataset = StockFusionDataset(
            df=df,
            qualitative_vector=qualitative_vector,
            feature_cols=feature_cols,
            target_col=target_col,
            window_size=self.window_size,
            prediction_horizon=self.prediction_horizon
        )
        
        # Get dimensions
        sample_x, _ = self.dataset[0]
        input_dim = sample_x.shape[1] # e.g. number of quant columns + embedding dimensions
        
        # Initialize model and optimizer
        self.model = LSTMForecastingModel(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            prediction_horizon=self.prediction_horizon
        )
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        
        # Create DataLoader
        dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)
        
        self.model.train()
        epoch_losses = []
        
        print("[ModelEngine] Starting model training...")
        for epoch in range(self.epochs):
            running_loss = 0.0
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * batch_x.size(0)
                
            epoch_loss = running_loss / len(self.dataset)
            epoch_losses.append(epoch_loss)
            
            log_str = f"Epoch {epoch+1}/{self.epochs} - Loss: {epoch_loss:.5f}"
            print(log_str)
            if progress_callback:
                progress_callback(epoch + 1, self.epochs, epoch_loss)
                
        return {
            'final_loss': epoch_losses[-1],
            'loss_history': epoch_losses,
            'input_dim': input_dim
        }

    def predict_future(self, 
                       df: pd.DataFrame, 
                       qualitative_vector: np.ndarray, 
                       feature_cols: List[str]) -> np.ndarray:
        """
        Perform continuous multi-step prediction vector representing 
        projected prices for the next 'X' steps.
        """
        if self.model is None or self.dataset is None:
            raise ValueError("Model has not been trained or initialized. Please run train_model first.")
            
        self.model.eval()
        
        # Construct the ultimate inference sequence (the last window_size rows of historical data)
        last_rows = df.tail(self.window_size)
        
        # Scalers fit during training must be reused for safe continuous projections
        scaled_quant = self.dataset.feature_scaler.transform(last_rows[feature_cols].values)
        
        # Replicate qualitative vector
        x_qual = np.tile(qualitative_vector, (self.window_size, 1))
        
        # Combine
        x_fused = np.hstack([scaled_quant, x_qual])
        
        # Convert to PyTorch Tensor
        x_tensor = torch.tensor(x_fused, dtype=torch.float32).unsqueeze(0) # [1, window_size, fused_dim]
        
        with torch.no_grad():
            prediction_scaled = self.model(x_tensor).squeeze(0).numpy() # [prediction_horizon]
            
        # Inverse scale prediction back to actual currency values
        prediction_actual = self.dataset.target_scaler.inverse_transform(
            prediction_scaled.reshape(-1, 1)
        ).flatten()
        
        return prediction_actual
