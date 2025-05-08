import torch


class BlendedDataset(torch.utils.data.Dataset):
    def __init__(self, weights, datasets, categories=None, num_samples=None, seq_length=None, tokenizer=None, **kwargs):
        self.weights = [len(dataset.dataset) if dataset else 1 for dataset in datasets] if not weights else weights
        self.datasets = datasets
        self.num_samples = num_samples if num_samples else sum([len(dataset) for dataset in self.datasets if dataset])
        self.num_datasets = len(self.datasets)
        self.dataset_index_map = self._build_dataset_index_map()
        self.categories = [torch.tensor(tokenizer.tokenize(str(category))) for category in categories] if categories else None
        self.seq_length = seq_length
        self.tokenizer = tokenizer

    def _build_dataset_index_map(self):
        error_threshold = -len(self)
        total_weight = sum(self.weights)
        normal_weight = [w / total_weight for w in self.weights]
        dataset_index_map = []
        data_sampled = [0 for _ in range(self.num_datasets)]
        for i in range(len(self)):
            max_error_index = -1
            max_error = error_threshold
            for j in range(self.num_datasets):
                if data_sampled[j] < len(self.datasets[j]):
                    error = normal_weight[j] * i - data_sampled[j]
                else:
                    error = error_threshold
                if error >= max_error:
                    max_error_index = j
                    max_error = error
            dataset_index_map.append((max_error_index, data_sampled[max_error_index]))
            data_sampled[max_error_index] += 1
        return dataset_index_map

    def __getitem__(self, idx):
        idx = idx % len(self)
        dataset_id, dataset_sample_id = self.dataset_index_map[idx]
        if self.categories:
            return {
                "dataset_id": torch.tensor([dataset_id]),
                "category": torch.tensor([self.categories[dataset_id]]),
                **self.datasets[dataset_id][dataset_sample_id],
            }
        else:
            return {
                "dataset_id": torch.tensor([dataset_id]),
                **self.datasets[dataset_id][dataset_sample_id],
            }

    def __len__(self):
        return self.num_samples