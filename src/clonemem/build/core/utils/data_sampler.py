import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from pathlib import Path


class BigFiveSampler:
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)

        # Check for required columns
        required_cols = ['O', 'C', 'E', 'A', 'N']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Data Missing Required Columns: {missing_cols}")

        # Normalize raw data from range [1,5] to [0,1]
        self.df[['O', 'C', 'E', 'A', 'N']] = (self.df[['O', 'C', 'E', 'A', 'N']] - 1) / 4

        self.original_df = self.df.copy()
        self.sampled_df = None
        self.filtered_df = None

    def sample_diverse(self, n: int = 200, output_path: str = None) -> pd.DataFrame:
        # Filtering data
        self.filtered_df = self._filter(self.df)

        # K-Means Clustering
        features = self.filtered_df[['O', 'C', 'E', 'A', 'N']].values
        kmeans = KMeans(
            n_clusters=n,
            random_state=42,
            n_init=10,
            max_iter=300
        )
        cluster_labels = kmeans.fit_predict(features)
        self.filtered_df = self.filtered_df.copy()
        self.filtered_df['cluster'] = cluster_labels

        sampled_indices = []
        sampled_clusters = []

        for cluster_id in range(n):
            cluster_mask = self.filtered_df['cluster'] == cluster_id
            cluster_data = self.filtered_df[cluster_mask]
            if len(cluster_data) == 0:
                continue

            # Choose point closest to the center of cluster
            center = kmeans.cluster_centers_[cluster_id]
            cluster_features = cluster_data[['O', 'C', 'E', 'A', 'N']].values
            distances = np.linalg.norm(cluster_features - center, axis=1)
            closest_idx = cluster_data.iloc[distances.argmin()].name

            sampled_indices.append(closest_idx)
            sampled_clusters.append(cluster_id)

        sampled_with_cluster = self.filtered_df.loc[sampled_indices, ['O', 'C', 'E', 'A', 'N']].copy()
        sampled_with_cluster['cluster'] = sampled_clusters
        sampled_with_cluster = sampled_with_cluster.reset_index(drop=True)

        self.sampled_df = sampled_with_cluster

        sampled_output = sampled_with_cluster[['O', 'C', 'E', 'A', 'N']].copy()

        # Save to file
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            sampled_output.round(2).to_csv(output_path, index=False)
            print(f"💾 Saved to: {output_path}")

        return sampled_output

    def _filter(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df.copy()

        # Filter data with intermediate values
        mid_range = ((filtered[['O', 'C', 'E', 'A', 'N']] > 0.4) &
                     (filtered[['O', 'C', 'E', 'A', 'N']] < 0.6)).all(axis=1)
        filtered = filtered[~mid_range]

        # Filter data with low variance
        variance = filtered[['O', 'C', 'E', 'A', 'N']].var(axis=1)
        filtered = filtered[variance > 0.01]

        # Filter data with extreme values
        all_extreme = ((filtered[['O', 'C', 'E', 'A', 'N']] < 0.1).all(axis=1) |
                       (filtered[['O', 'C', 'E', 'A', 'N']] > 0.9).all(axis=1))
        filtered = filtered[~all_extreme]

        return filtered

    def get_statistics(self, df: pd.DataFrame) -> dict:
        """获取数据集的统计信息"""
        stats = {
            'count': len(df),
            'mean': df[['O', 'C', 'E', 'A', 'N']].mean().to_dict(),
            'std': df[['O', 'C', 'E', 'A', 'N']].std().to_dict(),
            'min': df[['O', 'C', 'E', 'A', 'N']].min().to_dict(),
            'max': df[['O', 'C', 'E', 'A', 'N']].max().to_dict(),
        }
        return stats
