import os
import gc
import json
import time
import logging
import asyncio
import aiohttp
import requests
import zipfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from .replay_analyzer import ReplayAnalyzer

class BattleNetScraper:
    def __init__(self, config: Dict):
        """初始化 Battle.net 重播收集器"""
        self.client_id = config.get('client_id')
        self.client_secret = config.get('client_secret')
        self.replay_dir = config.get('replay_dir', 'replays')
        self.download_dir = config.get('download_dir', 'download')

        # API 配置
        self.api_base_url = 'https://us.api.blizzard.com'
        self.api_namespace = 's2-client-replays'
        self.oauth_host = "https://us.battle.net"

        self.stats = {
            'start_time': datetime.now().isoformat(),
            'total_requests': 0,
            'successful_downloads': 0,
            'errors': 0,
            'replay_packs': 0,
            'replays_analysis': None
        }

        # 令牌管理
        self.access_token = None
        self.token_expiry = 0

        # 建立目錄
        Path(self.replay_dir).mkdir(parents=True, exist_ok=True)
        Path(self.download_dir).mkdir(parents=True, exist_ok=True)

        # 初始化分析器
        self.analyzer = ReplayAnalyzer(self.replay_dir)

        logging.info(f"初始化 Battle.net 重播收集器")

    async def _get_token(self) -> Optional[str]:
        """獲取 OAuth 訪問令牌"""
        try:
            if self.access_token and time.time() < self.token_expiry:
                return self.access_token

            headers = {'Content-Type': 'application/json'}
            params = {'grant_type': 'client_credentials'}
            auth = aiohttp.BasicAuth(self.client_id, self.client_secret)

            async with aiohttp.ClientSession() as session:
                async with session.post(
                        f'{self.oauth_host}/oauth/token',
                        headers=headers,
                        params=params,
                        auth=auth
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        self.access_token = data['access_token']
                        self.token_expiry = time.time() + data.get('expires_in', 86399)
                        logging.info(f"成功獲取訪問令牌: {self.access_token[:10]}...")
                        return self.access_token
                    else:
                        logging.error(f"獲取訪問令牌失敗: HTTP {response.status}")
                        return None

        except Exception as e:
            logging.error(f"獲取訪問令牌時發生錯誤: {str(e)}")
            return None

    async def _make_api_request(self, url: str, params: Dict = None) -> Optional[Dict]:
        """發送 API 請求"""
        try:
            if not self.access_token:
                token = await self._get_token()
                if not token:
                    return None

            headers = {
                'Authorization': f'Bearer {self.access_token}',
                'Accept': 'application/json'
            }

            if params is None:
                params = {}
            params['namespace'] = self.api_namespace

            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params) as response:
                    self.stats['total_requests'] += 1

                    if response.status == 200:
                        return await response.json()
                    else:
                        error_text = await response.text()
                        logging.error(f"API 請求失敗: HTTP {response.status}")
                        logging.error(f"錯誤詳情: {error_text}")
                        return None

        except Exception as e:
            logging.error(f"API 請求時發生錯誤: {str(e)}")
            return None

    async def search_replay_packs(self, client_version: str) -> List[str]:
        """搜索指定版本的重播包"""
        meta_urls = []
        page = 1

        while True:
            params = {
                'client_version': client_version,
                '_pageSize': 100,
                '_page': page
            }

            response = await self._make_api_request(
                f'{self.api_base_url}/data/sc2/search/archive',
                params
            )

            if not response:
                break

            for result in response.get('results', []):
                if result.get('data', {}).get('client_version') == client_version:
                    meta_urls.append(result['key']['href'])

            if response.get('pageCount', 0) <= page:
                break

            page += 1

        return meta_urls

    async def get_base_url(self) -> Optional[str]:
        """獲取基礎下載URL"""
        response = await self._make_api_request(
            f'{self.api_base_url}/data/sc2/archive_url/base_url'
        )
        return response.get('base_url') if response else None

    async def download_replay_pack(self, url: str, file_name: str) -> bool:
        """下載重播包"""
        try:
            file_path = Path(self.download_dir) / file_name

            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        return False

                    content_length = int(response.headers['Content-Length'])
                    logging.info(f"下載重播包: {file_name} ({content_length // 1024 ** 2} MB)")

                    if file_path.exists() and file_path.stat().st_size == content_length:
                        logging.info(f"重播包已存在: {file_name}")
                        return True

                    with open(file_path, 'wb') as f:
                        while True:
                            chunk = await response.content.read(8192)
                            if not chunk:
                                break
                            f.write(chunk)

                    return True

        except Exception as e:
            logging.error(f"下載重播包時發生錯誤: {str(e)}")
            return False

    async def extract_replay_pack(self, file_path: Path) -> bool:
        """解壓重播包"""
        try:
            logging.info(f"解壓重播包: {file_path.name}")

            if file_path.stat().st_size <= 22:  # 空的zip文件大小
                logging.warning(f"重播包為空: {file_path.name}")
                return False

            with zipfile.ZipFile(file_path) as zip_file:
                zip_file.extractall(
                    path=self.replay_dir,
                    pwd=b'iagreetotheeula'  # 重播包的標準密碼
                )
            return True

        except Exception as e:
            logging.error(f"解壓重播包時發生錯誤: {str(e)}")
            return False

    async def collect_and_analyze(self, version: str = "4.10.0"):
        """收集並分析重播"""
        try:
            logging.info(f"開始收集 StarCraft II {version} 版本的重播")

            # 搜索重播包
            meta_urls = await self.search_replay_packs(version)
            if not meta_urls:
                logging.error(f"找不到版本 {version} 的重播包")
                return

            # 獲取下載基礎URL
            base_url = await self.get_base_url()
            if not base_url:
                logging.error("無法獲取下載基礎URL")
                return

            logging.info(f"找到 {len(meta_urls)} 個重播包")

            # 下載並解壓
            for i, meta_url in enumerate(meta_urls, 1):
                await self._process_replay_pack(base_url, meta_url, i, len(meta_urls))

            # 分析收集到的重播
            logging.info("開始分析收集到的重播...")
            analysis_results = self.analyzer.process_replays()
            self.stats['replay_analysis'] = self.analyzer.get_analysis_summary()

            # 記錄結果
            self._save_results()

            logging.info(f"重播收集與分析完成: "
                        f"下載成功: {self.stats['successful_downloads']}, "
                        f"解析成功: {self.stats['replay_analysis']['stats']['successful_analysis']}")

        except Exception as e:
            logging.error(f"收集重播時發生錯誤: {str(e)}")
        finally:
            await self._cleanup()

    async def _process_replay_pack(self, base_url: str, meta_url: str,
                                   current: int, total: int):
        """處理單個重播包"""
        try:
            # 獲取重播包資訊
            meta_info = await self._make_api_request(meta_url)
            if not meta_info:
                return

            # 下載並解壓重播包
            archive_url = f"{base_url}/{meta_info['path']}"
            file_name = archive_url.split('/')[-1]
            file_path = Path(self.download_dir) / file_name

            if await self.download_replay_pack(archive_url, file_name):
                self.stats['successful_downloads'] += 1

                # 解壓重播包
                if await self.extract_replay_pack(file_path):
                    file_path.unlink()  # 刪除壓縮包
                    self.stats['replay_packs'] += 1

            logging.info(f"處理進度: {current}/{total}")

        except Exception as e:
            logging.error(f"處理重播包時發生錯誤: {str(e)}")
            self.stats['errors'] += 1

    def _save_results(self):
        """保存收集和分析結果"""
        try:
            self.stats['end_time'] = datetime.now().isoformat()

            # 建立結果目錄
            results_dir = Path(self.replay_dir) / 'results'
            results_dir.mkdir(exist_ok=True)

            # 保存收集統計
            collection_stats = Path(results_dir) / 'collection_stats.json'
            with open(collection_stats, 'w', encoding='utf-8') as f:
                json.dump(self.stats, f, indent=2, ensure_ascii=False)

            # 保存分析結果
            analysis_file = Path(results_dir) / 'analysis_results.json'
            with open(analysis_file, 'w', encoding='utf-8') as f:
                json.dump(self.analyzer.get_analysis_summary(), f,
                          indent=2, ensure_ascii=False)

            logging.info(f"結果已保存到 {results_dir}")

        except Exception as e:
            logging.error(f"保存結果時發生錯誤: {str(e)}")

    async def _cleanup(self):
        """清理資源"""
        try:
            # 清理下載目錄
            if os.path.exists(self.download_dir):
                for file in os.listdir(self.download_dir):
                    file_path = os.path.join(self.download_dir, file)
                    try:
                        if os.path.isfile(file_path):
                            os.unlink(file_path)
                    except Exception as e:
                        logging.warning(f"清理檔案 {file_path} 時發生錯誤: {str(e)}")

            # 觸發垃圾回收
            gc.collect()

            logging.info("清理完成")

        except Exception as e:
            logging.error(f"清理過程中發生錯誤: {str(e)}")