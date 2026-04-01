import torch
import os

from utils.torch_load_compat import torch_load_checkpoint
from tqdm import tqdm
from pathlib import Path

@torch.no_grad()
def generate_teacher_features(model, data_loader, device, max_samples=float('inf')):
    """
    Run teacher-model inference and collect features for PCA fitting.
    
    Args:
        model (nn.Module): Teacher model.
        data_loader (DataLoader): Data loader used for feature extraction, typically the validation set.
        device (torch.device): Device used for inference.

    Returns:
        torch.Tensor: Concatenated feature tensor with shape [N, C].
    """
    model.eval()
    model.to(device)
    all_features = []
    print(f"Generating teacher features for PCA...")
    
    num_collected = 0 # 
    for data_batch in tqdm(data_loader, desc="Extracting Teacher Features"):
        if len(data_batch) == 3:
            samples, _, _ = data_batch
        else:
            samples, _ = data_batch
        
        samples = samples.to(device, non_blocking=True)
        
        features, _ = model(samples)
        
        all_features.append(features.cpu())

        num_collected += features.shape[0]
        if num_collected >= max_samples:
            print(f"\nCollected {num_collected} samples (target: {max_samples}), stopping PCA feature extraction.")
            break

    if not all_features:
        raise RuntimeError("No features were extracted. Check data loader and teacher model.")
    
    print("Concatenating all features...")
    all_features_tensor = torch.cat(all_features, dim=0)
    print(f"Generated feature tensor of shape: {all_features_tensor.shape}")
    if all_features_tensor.dim() == 3:
        N, L, C = all_features_tensor.shape
        print(f"Reshaping 3D features [N, L, C] ({N}, {L}, {C}) to [N*L, C] ({N*L}, {C}) for PCA fitting.")
        all_features_tensor = all_features_tensor.reshape(N * L, C)    
    
    return all_features_tensor

class PCAWhitening:
    """
    Reworked PCAWhitening implementation.
    - __init__: initialize buffers only.
    - fit: estimate PCA parameters from feature tensors and save them.
    - load_params: load precomputed PCA parameters.
    - transform: apply the PCA projection.
    """
    def __init__(self, epsilon=1e-5):
        self.epsilon = epsilon
        self.mean = None
        self.std = None
        self.eigenvectors = None

    def fit(self, features, n_components, save_path=None):
        """
        Fit PCA parameters from the provided feature tensor.
        
        Args:
            features (torch.Tensor): Feature tensor with shape [N, C].
            n_components (int or float): Number of principal components or retained variance ratio.
            save_path (str or Path): Output path for saved PCA parameters.
        """
        if features is None:
            raise ValueError("Features must be provided to fit method.")
        
        X = features.float()
        
        if save_path is None:
            raise ValueError("save_path must be specified")
        
        print(f"Fitting PCA for {n_components} components...")
        
        self.mean = torch.mean(X, dim=0)
        self.std = torch.std(X, dim=0)
        X_standardized = (X - self.mean) / (self.std + self.epsilon)
        
        print("Calculating covariance matrix...")
        covariance_matrix = torch.mm(X_standardized.T, X_standardized) / (X_standardized.size(0) - 1)
        
        print("Calculating eigenvectors (Eigendecomposition)...")
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance_matrix, UPLO='U')
        
        self.origin_eigenvalues, self.origin_eigenvectors = eigenvalues, eigenvectors
        idx = eigenvalues.argsort(descending=True)
        eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]
        
        if n_components < 1:
            cum_var_explained = torch.cumsum(eigenvalues, dim=0) / torch.sum(eigenvalues)
            n_components = torch.searchsorted(cum_var_explained, n_components) + 1
        
        print(f"Selecting top {n_components} principal components.")
        self.eigenvalues = eigenvalues[:n_components]
        self.eigenvectors = eigenvectors[:, :n_components]

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f'Saving PCA parameters to: {save_path}')
        torch.save({
            'mean': self.mean, 
            'std': self.std, 
            'eigenvectors': self.eigenvectors
        }, save_path)
        print('PCA fitting and saving complete.')

    def load_params(self, path):
        """Load precomputed PCA parameters."""
        print(f"Loading PCA parameters from: {path}")
        params = torch_load_checkpoint(path, map_location='cpu')
        self.mean = params['mean']
        self.std = params['std']
        self.eigenvectors = params['eigenvectors']

    def transform(self, X):
        """
        Apply the PCA transform (standardization plus projection).
        
        Args:
            X (torch.Tensor): Input features with shape [B, C].
        
        Returns:
            torch.Tensor: Transformed features with shape [B, n_components].
        """
        if self.mean is None or self.std is None or self.eigenvectors is None:
             raise RuntimeError("PCA parameters are not loaded or fitted. Call fit() or load_params() first.")
        
        device = X.device
        
        self.eigenvectors = self.eigenvectors.to(device)
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)

        X_standardized = (X - self.mean) / (self.std + self.epsilon)
        
        return torch.matmul(X_standardized, self.eigenvectors)