import logging


def setup_logging():
    """設置日誌"""
    logging.basicConfig(
        level=logging.WARNING,  # 改為 WARNING 級別
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('sc2_training.log'),  # 詳細日誌寫入檔案
            logging.StreamHandler()  # 控制台只顯示重要訊息
        ]
    )

    # 設置 sc2reader 的日誌級別為 ERROR
    logging.getLogger('sc2reader').setLevel(logging.ERROR)

    # 設置其他模組的日誌級別
    logging.getLogger('__main__').setLevel(logging.INFO)
    logging.getLogger('train').setLevel(logging.WARNING)