import multiprocessing
import torch
import gc
import sys
import os
from MyDataset import MyDataset
from  Hparam import hparam
# 确保导入所需的模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def process_task_teacher(key, key_idx, image_path):
    try:
        dataset = MyDataset.load(image_path, None)
        print(f"进程开始执行: key_idx={key_idx}, key={key}")
        from train_all import train_teacher, test_teacher
        train_teacher(key, key_idx, dataset)
        test_teacher(key, key_idx, dataset)
        print(f"进程执行完成: key_idx={key_idx}, key={key}")
    except Exception as e:
        print(f"进程执行出错: key_idx={key_idx}, 错误={str(e)}")
        import traceback
        traceback.print_exc()
def process_task_student(key, key_idx, image_path):
    try:

        dataset = MyDataset.load(image_path, None)
        print(f"进程开始执行: key_idx={key_idx}, key={key}")
        from train_all import train_student
        train_student(key, key_idx, dataset)
        print(f"进程执行完成: key_idx={key_idx}, key={key}")
    except Exception as e:
        print(f"进程执行出错: key_idx={key_idx}, 错误={str(e)}")
        import traceback
        traceback.print_exc()
def process_task_student_test(key, key_idx, image_path):
    try:
        dataset = MyDataset.load(image_path, None)
        print(f"进程开始执行: key_idx={key_idx}, key={key}")
        from train_all import test_student
        test_student(key, key_idx, dataset)
        print(f"进程执行完成: key_idx={key_idx}, key={key}")
    except Exception as e:
        print(f"进程执行出错: key_idx={key_idx}, 错误={str(e)}")
        import traceback
        traceback.print_exc()
def run_with_processes(start_idx=0):
    multiprocessing.set_start_method('spawn', force=True)
    image_path=hparam.image_path
    keys = [
        ['bladder', 'placenta_accreta', 'placenta', 'uterine_myometrium'],
        ['bladder', 'placenta_accreta', 'placenta'],
        ['bladder', 'placenta_accreta', 'uterine_myometrium'],
        ['bladder', 'placenta', 'uterine_myometrium'],
        ['placenta_accreta', 'placenta', 'uterine_myometrium'],
        ['bladder', 'placenta_accreta'],
        ['bladder', 'placenta'],
        ['bladder', 'uterine_myometrium'],
        ['placenta_accreta', 'placenta'],
        ['placenta_accreta', 'uterine_myometrium'],
        ['placenta', 'uterine_myometrium'],
        ['bladder'],
        ['placenta_accreta'],
        ['placenta'],
        ['uterine_myometrium']
    ]

    # 按顺序执行每个进程
    for i in range(len(keys)-1, len(keys)):
        key = keys[i]
        print(f'准备启动进程: key_idx={i}, key={key}')
        process = multiprocessing.Process(
            target=process_task_teacher,
            args=(key, i, image_path)
        )
        process.start()
        process.join()
        torch.cuda.empty_cache()
        gc.collect()
        process = multiprocessing.Process(
            target=process_task_student,
            args=(key, i, hparam.image_path)
        )
        process.start()
        process.join()
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        process = multiprocessing.Process(
            target=process_task_student_test,
            args=(key, i, image_path)
        )
        process.start()
        process.join()
        torch.cuda.empty_cache()
        gc.collect()
        print(f'进程已完成并释放资源: key_idx={i}')
if __name__ == '__main__':
    run_with_processes()


