import traceback
try:
    import train_model
    res = train_model.train()
    print("=== MODEL TRAINING SUCCESS ===")
    print(res)
except Exception as e:
    print("=== MODEL TRAINING ERROR ===")
    traceback.print_exc()
