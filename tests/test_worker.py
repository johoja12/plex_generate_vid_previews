"""
Tests for worker.py module.

Tests Worker class, WorkerPool, threading, task assignment,
progress tracking, and error handling.
"""

import time
import queue
import pytest
from unittest.mock import MagicMock, patch
import threading

from plex_generate_previews.worker import Worker, WorkerPool
from plex_generate_previews.media_processing import CodecNotSupportedError


class TestWorker:
    """Test Worker class functionality."""
    
    def test_worker_initialization(self):
        """Test worker is initialized correctly."""
        worker = Worker(0, 'GPU', 'NVIDIA', 'cuda', 0, 'NVIDIA GeForce RTX 3080')
        
        assert worker.worker_id == 0
        assert worker.worker_type == 'GPU'
        assert worker.gpu == 'NVIDIA'
        assert worker.gpu_device == 'cuda'
        assert worker.gpu_index == 0
        assert worker.gpu_name == 'NVIDIA GeForce RTX 3080'
        assert worker.is_busy == False
        assert worker.completed == 0
        assert worker.failed == 0
    
    def test_worker_is_available(self):
        """Test availability check."""
        worker = Worker(0, 'CPU')
        
        assert worker.is_available() == True
        
        worker.is_busy = True
        assert worker.is_available() == False
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_assign_task(self, mock_process):
        """Test task assignment."""
        worker = Worker(0, 'CPU')
        config = MagicMock()
        plex = MagicMock()
        
        # Mock process_item to return quickly
        mock_process.return_value = None
        
        worker.assign_task(
            '100',
            config,
            plex,
            media_title='Test Movie',
            media_type='movie',
            title_max_width=30
        )
        
        assert worker.is_busy == True
        assert worker.current_task == '100'
        assert worker.media_title == 'Test Movie'
        assert worker.media_type == 'movie'
        
        # Wait for thread to complete
        time.sleep(0.1)
    
    def test_worker_assign_task_when_busy(self):
        """Test that assigning task to busy worker raises error."""
        worker = Worker(0, 'CPU')
        worker.is_busy = True
        
        config = MagicMock()
        plex = MagicMock()
        
        with pytest.raises(RuntimeError):
            worker.assign_task('100', config, plex)
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_check_completion(self, mock_process):
        """Test completion detection."""
        worker = Worker(0, 'CPU')
        config = MagicMock()
        plex = MagicMock()
        
        mock_process.return_value = None
        
        worker.assign_task('100', config, plex, media_title='Test', media_type='movie')
        
        # Should be busy initially
        assert worker.is_busy == True
        
        # Wait for task to complete
        time.sleep(0.2)
        
        # Check completion
        completed = worker.check_completion()
        assert completed == True
        assert worker.is_busy == False
    
    def test_worker_progress_data(self):
        """Test getting progress data."""
        worker = Worker(0, 'GPU', 'NVIDIA', 'cuda', 0, 'RTX 3080')
        worker.progress_percent = 50
        worker.speed = "2.5x"
        worker.frame = 1000
        worker.fps = 30.0
        
        data = worker.get_progress_data()
        
        assert data['progress_percent'] == 50
        assert data['speed'] == "2.5x"
        assert data['frame'] == 1000
        assert abs(data['fps'] - 30.0) < 0.1
        assert data['worker_id'] == 0
        assert data['worker_type'] == 'GPU'
    
    def test_worker_find_available(self):
        """Test finding first available worker."""
        workers = [
            Worker(0, 'GPU'),
            Worker(1, 'GPU'),
            Worker(2, 'CPU'),
        ]
        
        # All available
        available = Worker.find_available(workers)
        assert available == workers[0]
        
        # First two busy
        workers[0].is_busy = True
        workers[1].is_busy = True
        available = Worker.find_available(workers)
        assert available == workers[2]
        
        # All busy
        workers[2].is_busy = True
        available = Worker.find_available(workers)
        assert available is None
    
    def test_worker_format_gpu_name(self):
        """Test GPU name formatting for display."""
        # Test NVIDIA GPU
        worker = Worker(0, 'GPU', 'NVIDIA', 'cuda', 0, 'NVIDIA GeForce RTX 3080')
        name = worker._format_gpu_name_for_display()
        assert len(name) == 10
        assert 'RTX' in name or 'NVIDIA' in name
        
        # Test AMD GPU
        worker = Worker(1, 'GPU', 'AMD', '/dev/dri/renderD128', 0, 'AMD Radeon RX 6800 XT')
        name = worker._format_gpu_name_for_display()
        assert len(name) == 10
        
        # Test Intel GPU
        worker = Worker(2, 'GPU', 'INTEL', '/dev/dri/renderD128', 0, 'Intel UHD Graphics 770')
        name = worker._format_gpu_name_for_display()
        assert len(name) == 10
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_thread_execution(self, mock_process):
        """Test that worker executes in background thread."""
        worker = Worker(0, 'CPU')
        config = MagicMock()
        plex = MagicMock()
        
        # Track if process_item was called
        call_count = [0]
        def mock_process_fn(*args, **kwargs):
            call_count[0] += 1
            time.sleep(0.1)  # Longer sleep to ensure thread is alive when checked
        
        mock_process.side_effect = mock_process_fn
        
        worker.assign_task('100', config, plex, media_title='Test', media_type='movie')
        
        # Give thread a moment to start
        time.sleep(0.01)
        
        # Should be running in background
        assert worker.current_thread is not None
        assert worker.current_thread.is_alive()
        
        # Wait for completion
        worker.current_thread.join(timeout=1)
        
        assert call_count[0] == 1
        assert worker.completed == 1
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_gpu_handles_codec_error(self, mock_process):
        """Test that GPU worker handles CodecNotSupportedError and adds to fallback queue."""
        worker = Worker(0, 'GPU', 'NVIDIA', 'cuda', 0, 'RTX 2060 SUPER')
        config = MagicMock()
        config.cpu_threads = 2
        plex = MagicMock()
        fallback_queue = queue.Queue()
        
        # Mock process_item to raise CodecNotSupportedError
        def mock_process_fn(*args, **kwargs):
            raise CodecNotSupportedError("Codec not supported by GPU")
        
        mock_process.side_effect = mock_process_fn
        
        worker.assign_task(
            '100',
            config,
            plex,
            media_title='AV1 Video',
            media_type='episode',
            cpu_fallback_queue=fallback_queue
        )
        
        # Wait for thread to complete
        time.sleep(0.2)
        
        # Worker should be marked as completed (task handed off to CPU)
        assert worker.completed == 1
        assert worker.failed == 0
        
        # Task should be in fallback queue
        assert not fallback_queue.empty()
        item_key, media_title, media_type = fallback_queue.get()
        assert item_key == '100'
        assert media_title == 'AV1 Video'
        assert media_type == 'episode'
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_gpu_codec_error_no_cpu_threads(self, mock_process):
        """Test GPU worker retries inline without GPU when CPU threads disabled."""
        worker = Worker(0, 'GPU', 'NVIDIA', 'cuda', 0, 'RTX 2060 SUPER')
        config = MagicMock()
        config.cpu_threads = 0  # CPU threads disabled
        plex = MagicMock()
        fallback_queue = queue.Queue()

        # Mock process_item: fails with GPU (CodecNotSupportedError),
        # but succeeds without GPU (inline CPU retry)
        call_count = [0]
        def mock_process_fn(item_key, gpu, gpu_device, cfg, plx, progress_callback=None):
            call_count[0] += 1
            if gpu is not None:
                raise CodecNotSupportedError("Codec not supported by GPU")
            # CPU retry succeeds
            return None

        mock_process.side_effect = mock_process_fn

        worker.assign_task(
            '100',
            config,
            plex,
            media_title='AV1 Video',
            media_type='episode',
            cpu_fallback_queue=fallback_queue
        )

        # Wait for thread to complete
        time.sleep(0.2)

        # Worker should have retried inline without GPU and succeeded
        assert worker.completed == 1
        assert worker.failed == 0
        assert call_count[0] == 2  # First GPU attempt + inline CPU retry

        # Fallback queue should be empty (inline retry, not queued)
        assert fallback_queue.empty()
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_cpu_handles_codec_error_as_failure(self, mock_process):
        """Test that CPU worker treats CodecNotSupportedError as unexpected failure."""
        worker = Worker(0, 'CPU')
        config = MagicMock()
        plex = MagicMock()
        
        # Mock process_item to raise CodecNotSupportedError
        def mock_process_fn(*args, **kwargs):
            raise CodecNotSupportedError("Codec not supported")
        
        mock_process.side_effect = mock_process_fn
        
        worker.assign_task('100', config, plex, media_title='Test', media_type='movie')
        
        # Wait for thread to complete
        time.sleep(0.2)
        
        # CPU worker should treat this as failure (unexpected on CPU)
        assert worker.failed == 1
        assert worker.completed == 0


class TestWorkerPool:
    """Test WorkerPool functionality."""
    
    def test_worker_pool_initialization(self):
        """Test worker pool creates workers correctly."""
        selected_gpus = [
            ('NVIDIA', 'cuda', {'name': 'RTX 3080'}),
            ('AMD', '/dev/dri/renderD128', {'name': 'RX 6800 XT'}),
        ]
        
        pool = WorkerPool(gpu_workers=4, cpu_workers=2, selected_gpus=selected_gpus)
        
        assert len(pool.workers) == 6
        # First 4 should be GPU workers
        assert pool.workers[0].worker_type == 'GPU'
        assert pool.workers[1].worker_type == 'GPU'
        assert pool.workers[2].worker_type == 'GPU'
        assert pool.workers[3].worker_type == 'GPU'
        # Last 2 should be CPU workers
        assert pool.workers[4].worker_type == 'CPU'
        assert pool.workers[5].worker_type == 'CPU'
        
        # Should have fallback queue
        assert hasattr(pool, 'cpu_fallback_queue')
        assert isinstance(pool.cpu_fallback_queue, queue.Queue)
    
    def test_worker_pool_gpu_assignment(self):
        """Test round-robin GPU assignment."""
        selected_gpus = [
            ('NVIDIA', 'cuda', {'name': 'RTX 3080'}),
            ('AMD', '/dev/dri/renderD128', {'name': 'RX 6800 XT'}),
        ]
        
        pool = WorkerPool(gpu_workers=4, cpu_workers=0, selected_gpus=selected_gpus)
        
        # Worker 0 and 2 should use GPU 0
        assert pool.workers[0].gpu_index == 0
        assert pool.workers[2].gpu_index == 0
        
        # Worker 1 and 3 should use GPU 1
        assert pool.workers[1].gpu_index == 1
        assert pool.workers[3].gpu_index == 1
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_process_items(self, mock_process):
        """Test processing items with worker pool."""
        # Track if mock was called
        mock_process.return_value = None
        
        selected_gpus = []
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=selected_gpus)
        
        config = MagicMock()
        plex = MagicMock()
        
        items = [
            ('1', 'Movie 1', 'movie'),
            ('2', 'Movie 2', 'movie'),
        ]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # All items should be processed
        total_completed = sum(w.completed for w in pool.workers)
        assert total_completed == 2
    
    @patch('plex_generate_previews.worker.process_item', return_value=None)
    def test_fast_task_publishes_final_progress_before_pool_exits(self, mock_process):
        pool = WorkerPool(gpu_workers=0, cpu_workers=1, selected_gpus=[])
        worker = pool.workers[0]
        assign_task = worker.assign_task
        progress_manager = MagicMock()

        def assign_and_finish(*args, **kwargs):
            assign_task(*args, **kwargs)
            worker.current_thread.join(timeout=2)
            assert not worker.current_thread.is_alive()

        with patch.object(worker, 'assign_task', side_effect=assign_and_finish):
            pool.process_items([('1', 'Existing preview', 'movie')], MagicMock(), MagicMock(), progress_manager)

        updates = [
            call.args[1] for call in progress_manager.update_worker.call_args_list
            if call.args[1].get('item_key') == '1'
        ]
        assert updates[-1]['progress_percent'] == 100
        assert not updates[-1]['is_busy']

    def test_worker_pool_has_busy_workers(self):
        """Test detection of busy workers."""
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        assert pool.has_busy_workers() == False
        
        pool.workers[0].is_busy = True
        assert pool.has_busy_workers() == True
    
    def test_worker_pool_has_available_workers(self):
        """Test detection of available workers."""
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        assert pool.has_available_workers() == True
        
        pool.workers[0].is_busy = True
        pool.workers[1].is_busy = True
        assert pool.has_available_workers() == False
    
    def test_worker_pool_shutdown(self):
        """Test graceful shutdown."""
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        # Should not crash
        pool.shutdown()
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_task_completion(self, mock_process):
        """Test that all tasks complete."""
        # Simulate slow processing
        def slow_process(*args, **kwargs):
            time.sleep(0.05)
            # Simulate progress update to mark item as processed
            progress_callback = kwargs.get('progress_callback')
            if progress_callback:
                progress_callback(100, 100, 100, speed="Finished") # 100% completed
            
        mock_process.side_effect = slow_process        
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        config = MagicMock()
        plex = MagicMock()
        
        items = [
            ('1', 'Movie 1', 'movie'),
            ('2', 'Movie 2', 'movie'),
            ('3', 'Movie 3', 'movie'),
            ('4', 'Movie 4', 'movie'),
        ]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # All 4 items should be completed
        total_completed = sum(w.completed for w in pool.workers)
        assert total_completed == 4
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_error_handling(self, mock_process):
        """Test that failed tasks are tracked."""
        # Simulate failures
        call_count = [0]
        def failing_process(*args, **kwargs):
            time.sleep(0.01)  # Small delay to simulate work
            call_count[0] += 1
            if call_count[0] % 2 == 0:
                raise Exception("Processing failed")
        
        mock_process.side_effect = failing_process
        
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        config = MagicMock()
        plex = MagicMock()
        
        items = [
            ('1', 'Movie 1', 'movie'),
            ('2', 'Movie 2', 'movie'),
            ('3', 'Movie 3', 'movie'),
            ('4', 'Movie 4', 'movie'),
        ]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # Some should fail
        total_failed = sum(w.failed for w in pool.workers)
        assert total_failed > 0
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_progress_updates(self, mock_process):
        """Test that progress callbacks work correctly."""
        # Add delay to ensure loop picks up progress
        def delayed_process(*args, **kwargs):
            time.sleep(0.05)
            # Call progress callback
            if 'progress_callback' in kwargs and kwargs['progress_callback']:
                kwargs['progress_callback'](50, 100, 200, speed="1.0x")
        
        mock_process.side_effect = delayed_process
        
        pool = WorkerPool(gpu_workers=0, cpu_workers=1, selected_gpus=[])
        
        config = MagicMock()
        plex = MagicMock()
        
        items = [('1', 'Movie 1', 'movie')]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # Progress update should have been called
        assert mock_progress_manager.update_worker.called
    
    def test_worker_statistics(self):
        """Test worker completed/failed statistics."""
        pool = WorkerPool(gpu_workers=0, cpu_workers=2, selected_gpus=[])
        
        pool.workers[0].completed = 5
        pool.workers[0].failed = 1
        pool.workers[1].completed = 3
        pool.workers[1].failed = 2
        
        total_completed = sum(w.completed for w in pool.workers)
        total_failed = sum(w.failed for w in pool.workers)
        
        assert total_completed == 8
        assert total_failed == 3
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_cpu_fallback_on_codec_error(self, mock_process):
        """Test that GPU worker codec errors are re-queued to CPU workers."""
        call_order = []
        
        def mock_process_fn(item_key, gpu, gpu_device, config, plex, progress_callback=None):
            call_order.append((item_key, gpu))
            time.sleep(0.01)
            # First call from GPU worker - raise codec error
            if gpu is not None:
                raise CodecNotSupportedError("Codec not supported by GPU")
            # Second call from CPU worker - succeed
            return None
        
        mock_process.side_effect = mock_process_fn
        
        selected_gpus = [('NVIDIA', 'cuda', {'name': 'RTX 2060 SUPER'})]
        pool = WorkerPool(gpu_workers=1, cpu_workers=1, selected_gpus=selected_gpus)
        
        config = MagicMock()
        config.cpu_threads = 1
        plex = MagicMock()
        
        items = [
            ('1', 'AV1 Video', 'episode'),
        ]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # Wait a bit longer for threads to complete and fallback queue to process
        time.sleep(0.2)
        
        # Should have been called twice: once from GPU, once from CPU
        assert len(call_order) == 2, f"Expected 2 calls, got {len(call_order)}: {call_order}"
        assert call_order[0] == ('1', 'NVIDIA')  # GPU worker tried first
        assert call_order[1] == ('1', None)  # CPU worker succeeded
        
        # GPU worker should be marked as completed (task handed off)
        assert pool.workers[0].completed == 1
        assert pool.workers[0].failed == 0
        
        # CPU worker should have processed it successfully
        assert pool.workers[1].completed == 1
        assert pool.workers[1].failed == 0
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_fallback_queue_priority(self, mock_process):
        """Test that fallback queue items are prioritized for CPU workers."""
        call_order = []
        
        def mock_process_fn(item_key, gpu, gpu_device, config, plex, progress_callback=None):
            call_order.append((item_key, gpu))
            time.sleep(0.01)
            # GPU workers raise codec error
            if gpu is not None:
                raise CodecNotSupportedError("Codec not supported")
            # CPU workers succeed
            return None
        
        mock_process.side_effect = mock_process_fn
        
        selected_gpus = [('NVIDIA', 'cuda', {'name': 'RTX 2060'})]
        pool = WorkerPool(gpu_workers=1, cpu_workers=2, selected_gpus=selected_gpus)
        
        config = MagicMock()
        config.cpu_threads = 2
        plex = MagicMock()
        
        # Mix of regular items and items that will fail on GPU
        items = [
            ('1', 'Normal Video', 'movie'),
            ('2', 'AV1 Video', 'episode'),
            ('3', 'Normal Video 2', 'movie'),
        ]
        
        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None
        
        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)
        
        # Wait a bit longer for all threads and fallback queue to process
        time.sleep(0.2)
        
        # Verify all items were processed
        total_completed = sum(w.completed for w in pool.workers)
        assert total_completed >= 3  # At least 3 items processed
        
        # CPU workers should have processed fallback items
        cpu_completed = sum(w.completed for w in pool.workers if w.worker_type == 'CPU')
        assert cpu_completed > 0
    
    @patch('plex_generate_previews.worker.process_item')
    def test_worker_pool_fallback_queue_no_cpu_workers(self, mock_process):
        """Test that GPU worker retries inline without GPU when no CPU workers available."""
        def mock_process_fn(item_key, gpu, gpu_device, config, plex, progress_callback=None):
            time.sleep(0.01)
            # GPU worker raises codec error
            if gpu is not None:
                raise CodecNotSupportedError("Codec not supported")
            # Inline CPU retry succeeds
            return None

        mock_process.side_effect = mock_process_fn

        selected_gpus = [('NVIDIA', 'cuda', {'name': 'RTX 2060'})]
        pool = WorkerPool(gpu_workers=1, cpu_workers=0, selected_gpus=selected_gpus)

        config = MagicMock()
        config.cpu_threads = 0  # No CPU threads
        plex = MagicMock()

        items = [
            ('1', 'AV1 Video', 'episode'),
        ]

        # Mock progress manager
        mock_progress_manager = MagicMock()
        mock_progress_manager.init_workers.return_value = None
        mock_progress_manager.update_main_progress.return_value = None
        mock_progress_manager.update_worker.return_value = None
        mock_progress_manager.cleanup_workers.return_value = None

        pool.process_items(items, config, plex, mock_progress_manager, title_max_width=20)

        # GPU worker should have retried inline and succeeded
        assert pool.workers[0].failed == 0
        assert pool.workers[0].completed == 1
