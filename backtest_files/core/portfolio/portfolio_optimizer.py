"""
Portfolio Optimizer with Hierarchical Risk Parity (HRP)

Implements HRP algorithm for optimal portfolio construction.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.cluster.hierarchy import dendrogram, linkage, to_tree, cut_tree
from scipy.spatial.distance import squareform
import logging

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class HRPOptimizer:
    """Hierarchical Risk Parity portfolio optimizer"""
    
    def __init__(self, config_loader: ConfigLoader = None):
        """
        Initialize the HRP optimizer
        
        Args:
            config_loader: Configuration loader instance
        """
        self.config_loader = config_loader or ConfigLoader()
        self.constraints = self.config_loader.load_optimization_constraints()
        
    def calculate_distance_matrix(self, corr_matrix: pd.DataFrame) -> np.ndarray:
        """
        Convert correlation matrix to distance matrix
        
        Args:
            corr_matrix: Correlation matrix
            
        Returns:
            Distance matrix
        """
        # Handle NaN values and ensure valid correlation range
        corr_clean = corr_matrix.fillna(0).values
        
        # Ensure matrix is symmetric
        corr_clean = (corr_clean + corr_clean.T) / 2
        
        # Clip correlations to valid range [-1, 1] to avoid numerical issues
        corr_clean = np.clip(corr_clean, -1, 1)
        
        # Ensure diagonal is exactly 1
        np.fill_diagonal(corr_clean, 1.0)
        
        # Distance = sqrt(0.5 * (1 - correlation))
        # Use maximum to ensure non-negative values
        distance_matrix = np.sqrt(np.maximum(0, 0.5 * (1 - corr_clean)))
        
        # Ensure diagonal is zero
        np.fill_diagonal(distance_matrix, 0)
        
        # Check for any NaN or inf values
        if np.isnan(distance_matrix).any() or np.isinf(distance_matrix).any():
            logger.warning("Distance matrix contains NaN or inf values, replacing with 0")
            distance_matrix = np.nan_to_num(distance_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.info(f"Calculated distance matrix: {distance_matrix.shape}")
        return distance_matrix
    
    def hierarchical_clustering(self, dist_matrix: np.ndarray) -> np.ndarray:
        """
        Perform hierarchical clustering on distance matrix
        
        Args:
            dist_matrix: Distance matrix
            
        Returns:
            Linkage matrix
        """
        hrp_params = self.constraints.get('hrp_parameters', {})
        method = hrp_params.get('linkage_method', 'ward')
        
        # Convert to condensed distance matrix (upper triangle)
        condensed_dist = squareform(dist_matrix, checks=False)
        
        # Check for any NaN or inf values in condensed matrix
        if np.isnan(condensed_dist).any() or np.isinf(condensed_dist).any():
            logger.warning("Condensed distance matrix contains NaN or inf values, replacing with small value")
            condensed_dist = np.nan_to_num(condensed_dist, nan=1e-10, posinf=1.0, neginf=0.0)
        
        # Add small value to avoid zero distances (which can cause issues with some linkage methods)
        min_nonzero = condensed_dist[condensed_dist > 0].min() if (condensed_dist > 0).any() else 1e-10
        condensed_dist = np.where(condensed_dist == 0, min_nonzero * 0.01, condensed_dist)
        
        # Perform hierarchical clustering
        try:
            link = linkage(condensed_dist, method=method)
        except ValueError as e:
            logger.warning(f"Linkage failed with {method}, falling back to 'single': {e}")
            # Fallback to single linkage which is more robust
            link = linkage(condensed_dist, method='single')
            method = 'single'
        
        logger.info(f"Performed hierarchical clustering with {method} linkage")
        return link
    
    def quasi_diagonalization(self, link: np.ndarray, 
                            labels: List[str]) -> List[str]:
        """
        Rearrange correlation matrix to have clusters along diagonal
        
        Args:
            link: Linkage matrix from hierarchical clustering
            labels: Original factor labels
            
        Returns:
            Reordered list of labels
        """
        # Get the order that would sort items by cluster
        def get_quasi_diag(link):
            """
            Recursively rearrange the dendrogram leaves
            """
            link = link.astype(int)
            sorted_items = []
            
            def recursive_sort(node_id, n_items):
                if node_id < n_items:
                    return [node_id]
                else:
                    left = int(link[node_id - n_items, 0])
                    right = int(link[node_id - n_items, 1])
                    return recursive_sort(left, n_items) + recursive_sort(right, n_items)
            
            n_items = link.shape[0] + 1
            sorted_items = recursive_sort(2 * n_items - 2, n_items)
            
            return sorted_items
        
        sorted_indices = get_quasi_diag(link)
        sorted_labels = [labels[i] for i in sorted_indices]
        
        logger.info(f"Quasi-diagonalization complete: {len(sorted_labels)} factors reordered")
        return sorted_labels
    
    def recursive_bisection(self, cov: pd.DataFrame, 
                           sorted_items: List[str]) -> Dict[str, float]:
        """
        Recursively allocate weights using risk parity within clusters
        
        Args:
            cov: Covariance matrix
            sorted_items: Quasi-diagonalized list of items
            
        Returns:
            Dictionary of weights
        """
        def get_cluster_var(cov, items):
            """Calculate variance of a cluster"""
            cov_slice = cov.loc[items, items]
            w = 1 / float(len(items))  # Equal weight within cluster
            cluster_var = w * cov_slice.sum().sum() * w
            return cluster_var
        
        def recursive_allocation(cov, items):
            """Recursively allocate weights"""
            if len(items) == 1:
                return {items[0]: 1.0}
            
            # Split items into two clusters
            n_split = len(items) // 2
            items_0 = items[:n_split]
            items_1 = items[n_split:]
            
            # Calculate cluster variances
            cluster_var_0 = get_cluster_var(cov, items_0)
            cluster_var_1 = get_cluster_var(cov, items_1)
            
            # Allocate between clusters inversely proportional to variance
            alpha_0 = 1 - cluster_var_0 / (cluster_var_0 + cluster_var_1)
            alpha_1 = 1 - alpha_0
            
            # Recursive allocation within clusters
            weights_0 = recursive_allocation(cov, items_0)
            weights_1 = recursive_allocation(cov, items_1)
            
            # Combine weights
            weights = {}
            for item, weight in weights_0.items():
                weights[item] = weight * alpha_0
            for item, weight in weights_1.items():
                weights[item] = weight * alpha_1
            
            return weights
        
        weights = recursive_allocation(cov, sorted_items)
        
        # Normalize weights to sum to 1
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        logger.info(f"Recursive bisection complete: allocated weights to {len(weights)} factors")
        return weights
    
    def calculate_covariance_from_correlation(self, corr_matrix: pd.DataFrame, 
                                             returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate covariance matrix from correlation and returns
        
        Args:
            corr_matrix: Correlation matrix
            returns_df: Returns DataFrame
            
        Returns:
            Covariance matrix
        """
        # Calculate standard deviations
        stds = returns_df.std()
        
        # Convert correlation to covariance: cov[i,j] = corr[i,j] * std[i] * std[j]
        cov_matrix = corr_matrix.copy()
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                factor_i = corr_matrix.columns[i]
                factor_j = corr_matrix.columns[j]
                cov_matrix.iloc[i, j] = corr_matrix.iloc[i, j] * stds[factor_i] * stds[factor_j]
        
        return cov_matrix
    
    def apply_constraints(self, weights: Dict[str, float]) -> Dict[str, float]:
        """
        Apply portfolio constraints to weights
        
        Args:
            weights: Raw weights from HRP
            
        Returns:
            Constrained weights
        """
        weight_limits = self.constraints.get('weight_limits', {})
        max_weight = weight_limits.get('max_single_strategy_weight', 0.15)
        min_weight = weight_limits.get('min_single_strategy_weight', 0.01)
        
        # Apply max weight constraint
        constrained_weights = {}
        excess_weight = 0
        
        for factor, weight in weights.items():
            if weight > max_weight:
                constrained_weights[factor] = max_weight
                excess_weight += weight - max_weight
            elif weight < min_weight:
                constrained_weights[factor] = min_weight
            else:
                constrained_weights[factor] = weight
        
        # Redistribute excess weight proportionally to unconstrained factors
        if excess_weight > 0:
            unconstrained_factors = [f for f, w in constrained_weights.items() 
                                    if w < max_weight and w > min_weight]
            
            if unconstrained_factors:
                unconstrained_sum = sum(constrained_weights[f] for f in unconstrained_factors)
                
                for factor in unconstrained_factors:
                    additional_weight = excess_weight * (constrained_weights[factor] / unconstrained_sum)
                    new_weight = constrained_weights[factor] + additional_weight
                    constrained_weights[factor] = min(new_weight, max_weight)
        
        # Normalize to sum to 1
        total_weight = sum(constrained_weights.values())
        constrained_weights = {k: v/total_weight for k, v in constrained_weights.items()}
        
        # Log weight adjustments
        adjustments = []
        for factor in weights:
            if abs(weights[factor] - constrained_weights[factor]) > 0.001:
                adjustments.append(f"{factor}: {weights[factor]:.3f} -> {constrained_weights[factor]:.3f}")
        
        if adjustments:
            logger.info(f"Applied constraints, adjusted {len(adjustments)} weights")
            for adj in adjustments[:5]:  # Show first 5 adjustments
                logger.debug(adj)
        
        return constrained_weights
    
    def optimize(self, corr_matrix: pd.DataFrame, 
                returns_df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Run HRP optimization
        
        Args:
            corr_matrix: Correlation matrix
            returns_df: Optional returns DataFrame for covariance calculation
            
        Returns:
            Dictionary of optimized weights
        """
        logger.info(f"Starting HRP optimization for {len(corr_matrix.columns)} factors")
        
        # Step 1: Calculate distance matrix
        dist_matrix = self.calculate_distance_matrix(corr_matrix)
        
        # Step 2: Hierarchical clustering
        link = self.hierarchical_clustering(dist_matrix)
        
        # Step 3: Quasi-diagonalization
        sorted_items = self.quasi_diagonalization(link, corr_matrix.columns.tolist())
        
        # Step 4: Calculate covariance matrix
        if returns_df is not None:
            cov_matrix = self.calculate_covariance_from_correlation(corr_matrix, returns_df)
        else:
            # Use correlation as proxy for covariance if returns not available
            cov_matrix = corr_matrix
        
        # Step 5: Recursive bisection
        weights = self.recursive_bisection(cov_matrix, sorted_items)
        
        # Step 6: Apply constraints
        constrained_weights = self.apply_constraints(weights)
        
        logger.info("HRP optimization complete")
        return constrained_weights
    
    def calculate_portfolio_metrics(self, weights: Dict[str, float], 
                                   returns_df: pd.DataFrame) -> Dict:
        """
        Calculate portfolio metrics given weights and returns
        
        Args:
            weights: Portfolio weights
            returns_df: Returns DataFrame
            
        Returns:
            Dictionary with portfolio metrics
        """
        # Create weights series aligned with returns columns
        weights_series = pd.Series(weights)[returns_df.columns]
        weights_series = weights_series.fillna(0)
        
        # Calculate portfolio returns
        portfolio_returns = (returns_df * weights_series).sum(axis=1)
        
        # Calculate metrics
        metrics = {
            'expected_return': portfolio_returns.mean() * 24 * 365,  # Annualized
            'volatility': portfolio_returns.std() * np.sqrt(24 * 365),  # Annualized
            'sharpe_ratio': portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(24 * 365),
            'max_weight': max(weights.values()),
            'min_weight': min(weights.values()),
            'effective_n': 1 / sum(w**2 for w in weights.values()),  # Effective number of factors
            'concentration': sum(sorted(weights.values(), reverse=True)[:5])  # Top 5 concentration
        }
        
        return metrics
    
    def get_clustering_info(self, corr_matrix: pd.DataFrame, n_clusters: int = 5) -> Dict[str, List[str]]:
        """
        Get factor clustering information
        
        Args:
            corr_matrix: Correlation matrix
            n_clusters: Number of clusters to create
            
        Returns:
            Dictionary mapping cluster IDs to factor lists
        """
        # Calculate distance and perform clustering
        dist_matrix = self.calculate_distance_matrix(corr_matrix)
        link = self.hierarchical_clustering(dist_matrix)
        
        # Cut tree to get cluster assignments
        clusters = cut_tree(link, n_clusters=n_clusters).flatten()
        
        # Create cluster dictionary
        cluster_dict = {}
        for i, factor in enumerate(corr_matrix.columns):
            cluster_id = f"cluster_{clusters[i]}"
            if cluster_id not in cluster_dict:
                cluster_dict[cluster_id] = []
            cluster_dict[cluster_id].append(factor)
        
        logger.info(f"Identified {len(cluster_dict)} clusters")
        for cluster_id, factors in cluster_dict.items():
            logger.info(f"  {cluster_id}: {len(factors)} factors")
        
        return cluster_dict


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create optimizer
    optimizer = HRPOptimizer()
    
    # Create sample correlation matrix
    np.random.seed(42)
    n_factors = 10
    factor_names = [f"factor_{i}" for i in range(n_factors)]
    
    # Generate random correlation matrix
    random_matrix = np.random.randn(n_factors, n_factors)
    cov = np.dot(random_matrix, random_matrix.T)
    d = np.diag(1 / np.sqrt(np.diag(cov)))
    corr_matrix = np.dot(np.dot(d, cov), d)
    corr_df = pd.DataFrame(corr_matrix, index=factor_names, columns=factor_names)
    
    print("\nSample Correlation Matrix:")
    print(corr_df.round(2))
    
    # Run optimization
    weights = optimizer.optimize(corr_df)
    
    print("\nOptimized Weights:")
    for factor, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        print(f"  {factor}: {weight:.3f}")
    
    print(f"\nTotal weight: {sum(weights.values()):.3f}")
    print(f"Max weight: {max(weights.values()):.3f}")
    print(f"Min weight: {min(weights.values()):.3f}")
    
    # Get clustering info
    clusters = optimizer.get_clustering_info(corr_df, n_clusters=3)
    print("\nCluster Assignments:")
    for cluster_id, factors in clusters.items():
        print(f"  {cluster_id}: {factors}")