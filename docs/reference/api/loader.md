# Loaders

Samples as numpy arrays, batched with or without PyTorch.

::: gripstream.loader.frames.GsxFrameDataset

::: gripstream.loader.frames.collate

::: gripstream.loader.frames.scale_images

::: gripstream.loader.numpy.NumpyLoader

::: gripstream.loader.torch.GsxTorchDataset

::: gripstream.loader.torch.make_dataloader

::: gripstream.loader.torch.GsxDataLoader

::: gripstream.loader.torch.BlockShuffleSampler

::: gripstream.loader.torch.ChunkShuffleBatchSampler

::: gripstream.loader.torch.InterleaveShuffleBatchSampler

::: gripstream.loader.language
    options:
      members: false

::: gripstream.loader.language.LanguageConfig

::: gripstream.loader.language.LanguageTable

::: gripstream.loader.language.to_imperative

::: gripstream.loader.mixture.MixtureDataset

::: gripstream.loader.mixture.MixtureInterleaveSampler

::: gripstream.loader.mixture.MixtureSampler

::: gripstream.loader.torch.TorchMixtureDataset

::: gripstream.loader.sampling.FrameIndex

::: gripstream.loader.sampling.RandomSampler

::: gripstream.loader.sampling.BlockSampler

::: gripstream.loader.sampling.ChunkBatchSampler

::: gripstream.loader.sampling.InterleaveBatchSampler

::: gripstream.loader.sampling.interleave_batches

::: gripstream.loader.sampling.SequentialSampler

::: gripstream.loader.sampling.block_shuffle

::: gripstream.loader.sampling.nearest_indices

::: gripstream.loader.jax

## Stopping and resuming

::: gripstream.loader.resume
    options:
      members: false

::: gripstream.loader.resume.ResumableLoader

## Multi-GPU training

::: gripstream.loader.distributed.init_distributed

::: gripstream.loader.distributed.destroy_distributed

::: gripstream.loader.distributed.dist_info

::: gripstream.loader.distributed.DistInfo

::: gripstream.loader.distributed.resolve_replicas

::: gripstream.loader.distributed.set_epoch

::: gripstream.loader.torch.DistributedRandomSampler

::: gripstream.loader.torch.DistributedSequentialSampler

## Shared-memory batch ring

::: gripstream.loader.ring.BatchRing

::: gripstream.loader.ring.RingLoader

## GPU decoding

::: gripstream.loader.device.DeviceLoader

::: gripstream.loader.device.DeviceFrameDecoder

::: gripstream.loader.device.yuv420_to_rgb

::: gripstream.loader.device.yuv_frames_to_rgb

::: gripstream.loader.device.convert_yuv
