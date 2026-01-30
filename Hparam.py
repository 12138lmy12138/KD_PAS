class hparam:
    seed=42
    epoch=200
    learning_rate=0.0005
    train_batch_size=8
    early_stop_patience = 60
    fold=4
    channel=1 #原图通道数
    num_classes=4 #分类数
    base_model='mamba' #resnet50 or mamba
    mask_keys=['bladder', 'placenta_accreta', 'placenta', 'uterine_myometrium']
    output_dir_root = '.'
    train_or_test='train'
    image_path = 'dataset/PAS/output/image_mask_dataset_224_224.pkl'
    patient_path = 'dataset/PAS/patients0716.csv'
    label='PASLabel'
    split_patient_path='dataset/PAS/output/'



