import os
import json
import copy
import time
import torch
import numpy as np
import pandas as pd
import configparser
import gc  # [新增] 引入垃圾回收
from copy import deepcopy

from models.model import ServerEncoder, ClientEncoder
from data_provider.data_factory import data_provider
from engines.client_avg import Engine_Forecasting

class Engine(object):
    '''
    server
    '''
    def __init__(self, args):
        args.device = torch.device('cuda:{}'.format(args.gpu))
        model_map_dict = {
            # 指向您本地的文件夹路径，假设 gpt2_local 在项目根目录
            'gpt2': './gpt2_local' 
        }
        self.data_name_map = {
            'ETTh1': 0,
            'ETTh2': 1,
            'ETTm1': 2,
            'ETTm2': 3,
            'Electricity': 4,
            'Weather': 5,
            'Exchange': 6,
            'Illness': 7
        }
        args.model_path = model_map_dict[args.lm_pretrain_model]
        if args.lm_pretrain_model == 'gpt2':
            self.server_encoder = ServerEncoder(args).to(args.device)
            args.d_model = self.server_encoder.d_model
            self.word_embeddings = self.server_encoder.backbone.get_input_embeddings().weight.clone().detach().requires_grad_(True)

        # 联邦共享的 Encoder
        self.client_encoder = ClientEncoder(args, self.word_embeddings).to(args.device)
        
        # 存储配置信息（纯文本，不占显存）
        self.client_meta_configs = [None] * len(self.data_name_map)
        self.client_heads = [None] * len(self.data_name_map)
        
        self.args = args

        self._print_trainable_parameters(self.server_encoder)
        self._init_client_configs() # 改名，只初始化配置

        self._print_trainable_parameters(self.server_encoder)
        self._construct_unified_dataloaders()

    def _print_trainable_parameters(self, server_encoder):
        freeze = 0
        trainable = 0
        for name, param in server_encoder.named_parameters():
            if param.requires_grad:
                trainable += param.nelement()
            else:
                freeze += param.nelement()
        self.args.logger.info('Trainable Params: {}, All Params: {}, Percent: {}'.format(
                              trainable, freeze + trainable, trainable / (freeze + trainable)))

    def _init_client_configs(self):
        # 初始化选择器
        self.client_train_selection = [0] * len(self.data_name_map)
        self.client_test_selection  = [0] * len(self.data_name_map)
        self.client_valid_set = []
        self.client_test_set = []
        self.train_batches = 0 # 估算总batch数
        self.client_train_set = []
        
        if self.args.is_training:
            df = pd.read_csv(self.args.training_list)
        else:
            df = pd.read_csv(self.args.inference_list)
            
        for i, row in df.iterrows():
            args = copy.deepcopy(self.args)
            data_name = row['Data']
            train_flag = row['Train']
            valid_flag = row['Valid']
            test_flag = row['Test']

            config = configparser.ConfigParser()
            config.read('data_configs/' + data_name + '.conf')
            data_config = config['config']

            args.data_path = data_config['data_path']
            args.data_reader = data_config['data_reader']
            args.data_id = data_config['data_id']
            args.features = data_config['features']
            args.seq_len = int(data_config['seq_len'])
            args.stride = int(data_config['stride'])
            args.batch_size = int(data_config['batch_size'])

            args.pred_len = int(row['Prediction'])
            args.mask_rate = self.args.mask_rate
            
            client_idx = self.data_name_map[data_name]
            
            # [修改] 只保存 args，不加载 DataLoaders
            if self.client_meta_configs[client_idx] is None:
                self.client_meta_configs[client_idx] = {
                    'args': args,
                    'train_flag': False,
                    'valid_flag': False,
                    'test_flag': False,
                    'estimated_batches': 0 # 预估
                }

            # 更新 Flag
            if self.args.is_training:
                if train_flag:
                    self.client_meta_configs[client_idx]['train_flag'] = True
                    # 简单估算 batch 数，不加载数据
                    # 假设数据量足够，给一个默认值，或者临时加载一次 dataset len
                    # 为了避免 OOM，我们这里先不加载。后续训练时动态获取真实 len
                    self.client_train_selection[client_idx] += 1
                    if self.client_train_selection[client_idx] <= 1:
                        self.client_train_set.append(client_idx)
                        
                if valid_flag:
                    self.client_meta_configs[client_idx]['valid_flag'] = True
                    if client_idx not in self.client_valid_set:
                        self.client_valid_set.append(client_idx)

                if test_flag:
                    self.client_meta_configs[client_idx]['test_flag'] = True
                    self.client_test_selection[client_idx] += 1
                    if self.client_test_selection[client_idx] <= 1:
                        self.client_test_set.append(client_idx)
            else:
                self.client_meta_configs[client_idx]['test_flag'] = True
                self.client_test_selection[client_idx] += 1
                if self.client_test_selection[client_idx] <= 1:
                    self.client_test_set.append(client_idx)
        
        # 修正 Total Batches 的计算（因为没有预加载，这里给一个大致的 scaling）
        # 在训练循环中我们会根据真实的 loader 长度来调整
        self.train_batches = 1000 # 伪默认值
    def _construct_unified_dataloaders(self):
        # [修改] 存储配置而不是 Engine 对象
        self.client_configs = [None] * len(self.data_name_map)
        # self.clients = [None] * len(self.data_name_map)
        self.client_train_selection = [0] * len(self.data_name_map)
        self.client_test_selection  = [0] * len(self.data_name_map)
        self.client_valid_set = []
        self.client_test_set = []
        self.train_batches = 0
        self.client_train_set = []
        if self.args.is_training:
            df = pd.read_csv(self.args.training_list)
        else:
            df = pd.read_csv(self.args.inference_list)
        for i, row in df.iterrows():
            args = copy.deepcopy(self.args)
            data_name = row['Data']
            train_flag = row['Train']
            valid_flag = row['Valid']
            test_flag = row['Test']

            config = configparser.ConfigParser()
            config.read('data_configs/' + data_name + '.conf')
            data_config = config['config']

            args.data_path = data_config['data_path']
            args.data_reader = data_config['data_reader']
            args.data_id = data_config['data_id']
            args.features = data_config['features']
            args.seq_len = int(data_config['seq_len'])
            args.stride = int(data_config['stride'])
            args.batch_size = int(data_config['batch_size'])

            args.pred_len = int(row['Prediction'])
            args.mask_rate = self.args.mask_rate

            client_idx = self.data_name_map[data_name]
            # if self.clients[client_idx] is None:
            #     client = Engine_Forecasting(args, self.server_encoder, self.client_encoder, self.client_head)
            #     self.clients[client_idx] = client
            # [修改] 初始化配置字典
            if self.client_configs[client_idx] is None:
                self.client_configs[client_idx] = {
                    'args': args,
                    'train_loader': None,
                    'valid_loader': None,
                    'test_loaders': [],
                    'train_batches': 0
                }

            setting = '{}_{}_{}_{}_{}_{}'.format(args.data_id, args.features, args.seq_len, args.pred_len, args.stride, args.batch_size, args.learning_rate)
            self.args.logger.info('***** Task: {} *****'.format(setting))

            if self.args.is_training:
                if train_flag:
                    _, train_loader = data_provider(args, 'train')
                    self.client_configs[client_idx]['train_loader'] = train_loader
                    self.client_configs[client_idx]['train_batches'] = len(train_loader)
                    
                    self.client_train_selection[client_idx] += 1
                    if self.client_train_selection[client_idx] <= 1:
                        self.train_batches += len(train_loader)
                        self.client_train_set.append(client_idx)
                if valid_flag:
                    _, valid_loader = data_provider(args, 'val')
                    self.client_configs[client_idx]['valid_loader'] = valid_loader
                    self.client_valid_set.append(client_idx)

                if test_flag:
                    _, test_loader = data_provider(args, 'test')
                    self.client_configs[client_idx]['test_loaders'].append(test_loader)
                    self.client_test_selection[client_idx] += 1
                    if self.client_test_selection[client_idx] <= 1:
                        self.client_test_set.append(client_idx)

            else:
                _, test_loader = data_provider(args, 'test')
                self.client_configs[client_idx]['test_loaders'].append(test_loader)
                self.client_test_selection[client_idx] += 1
                if self.client_test_selection[client_idx] <= 1:
                    self.client_test_set.append(client_idx)

    def train(self):
        self.args.logger.info('Start training!')

        # 归一化权重
        total_select = np.sum(self.client_train_selection)
        if total_select > 0:
            self.client_train_selection = np.array(self.client_train_selection) / total_select
        
        wait = 0
        best_valid_loss = np.array([5.0] * len(self.client_valid_set))
        
        for e in range(self.args.train_epochs):
            t1 = time.time()
            train_loss = []
            client_states = []
            
            # Shuffle clients
            np.random.shuffle(self.client_train_set)
            
            for idx in self.client_train_set:
                # 1. 获取配置
                config = self.client_meta_configs[idx]
                c_args = config['args']
                
                # 2. [核心] 现场加载 Train Loader
                # 此时显存应该是干净的
                _, train_loader = data_provider(c_args, 'train')
                real_batches = len(train_loader)
                
                # 3. 准备 Head
                current_head = None
                if self.client_heads[idx] is not None:
                    current_head = self.client_heads[idx].to(self.args.device)
                
                # 4. 创建临时 Engine (自带优化器)
                temp_client = Engine_Forecasting(
                    c_args, 
                    self.server_encoder, 
                    self.client_encoder, 
                    client_head=current_head,
                    optimizers=None # 让 Client 内部创建新的优化器
                )
                
                # 5. 注入 Loader
                temp_client.train_loaders = train_loader
                temp_client.train_batches = real_batches
                
                # 计算步数
                if self.args.local_batches == 'set':
                    # 动态计算 set batches
                    # target_batches = total_estimated * weight
                    # 这里简化逻辑：每个 Client 跑完自己的 1 个 Epoch 或者固定比例
                    steps = int(real_batches) # 跑完该数据集的一个完整 epoch
                else:
                    steps = real_batches
                    
                # 6. 训练
                loss, client_state = temp_client.train_split(
                    self.server_encoder, 
                    steps, 
                    deepcopy(self.client_encoder.state_dict())
                )
                train_loss.append(loss)
                
                # 7. 回收状态
                client_state_cpu = {k: v.cpu() for k, v in client_state.items()}
                client_states.append(client_state_cpu)
                
                if temp_client.client_head is not None:
                    self.client_heads[idx] = copy.deepcopy(temp_client.client_head).cpu()
                
                # 8. [极致清理]
                # 销毁 DataLoader
                del train_loader
                # 销毁 Engine (含优化器)
                del temp_client
                # 强制 GC
                gc.collect()
                torch.cuda.empty_cache()

            mtrain_loss = np.mean(train_loss) if len(train_loss) > 0 else 0
            t2 = time.time()
            self.args.logger.info('Epoch: {}, Train Time: {:.6f}, Train Loss: {:.6f}'.format(e + 1, t2 - t1, mtrain_loss))

            # 聚合
            if len(client_states) > 0:
                avg_state = self.average_weights(client_states)
                avg_state_gpu = {k: v.to(self.args.device) for k, v in avg_state.items()}
                self.client_encoder.load_state_dict(avg_state_gpu)

            # Valid
            v1 = time.time()
            valid_loss = []
            for idx in self.client_valid_set:
                config = self.client_meta_configs[idx]
                c_args = config['args']
                
                # 现场加载 Valid Loader
                _, valid_loader = data_provider(c_args, 'val')
                
                current_head = self.client_heads[idx].to(self.args.device) if self.client_heads[idx] else None
                temp_client = Engine_Forecasting(c_args, self.server_encoder, self.client_encoder, current_head)
                temp_client.valid_loaders = valid_loader
                
                loss = temp_client.valid_split(self.server_encoder, self.client_encoder.state_dict())
                valid_loss.append(loss)
                
                # 清理
                del valid_loader
                del temp_client
                gc.collect()
                torch.cuda.empty_cache()

            valid_loss = np.array(valid_loss)
            mvalid_loss = np.mean(valid_loss) if len(valid_loss) > 0 else 0
            
            # 计算 Improve (简化逻辑)
            improve = 0
            # 这里简单取平均 loss 比较，实际可以按 dataset 分别比较
            # 为防止 best_valid_loss 维度不匹配，这里取 mean
            current_mean_best = np.mean(best_valid_loss)
            if mvalid_loss < current_mean_best:
                improve = 1
                best_valid_loss = np.array([mvalid_loss] * len(self.client_valid_set)) # 更新
            
            v2 = time.time()
            self.args.logger.info(
                'Epoch: {}, Valid Time: {:.6f}, Valid Loss: {:.6f}'.format(e + 1, v2 - v1, mvalid_loss))

            if improve > 0:
                torch.save(self.server_encoder.state_dict(),
                           os.path.join(self.args.checkpoint, 'server_model_s' + str(self.args.seed) + '.pth'))
                for idx in self.client_train_set:
                    if self.client_heads[idx] is not None:
                         torch.save(self.client_heads[idx].state_dict(),
                               os.path.join(self.args.checkpoint, 'client_{}_head'.format(idx) + str(self.args.seed) + '.pth'))
                self.args.logger.info('Saving best model!')
                wait = 0
            else:
                wait += 1
                if wait == self.args.patience:
                    self.args.logger.info('Early stop at epoch {}'.format(e + 1))
                    break

        self.test()

    def test(self):
        self.args.logger.info('Start testing!')
        path_server = os.path.join(self.args.checkpoint, 'server_model_s' + str(self.args.seed) + '.pth')
        if os.path.exists(path_server):
            self.server_encoder.load_state_dict(torch.load(path_server))
            
        for idx in self.client_test_set:
            config = self.client_meta_configs[idx]
            c_args = config['args']
            path_head = os.path.join(self.args.checkpoint, 'client_{}_head'.format(idx) + str(self.args.seed) + '.pth')
            
            # 现场加载 Test Loader
            _, test_loader = data_provider(c_args, 'test')
            
            temp_client = Engine_Forecasting(c_args, self.server_encoder, self.client_encoder, None)
            temp_client.test_loaders = [test_loader] # 注意这里转成 list
            
            temp_client.test_split(self.server_encoder, path_head)
            
            del test_loader
            del temp_client
            gc.collect()
            torch.cuda.empty_cache()

    def average_weights(self, w):
        w_avg = copy.deepcopy(w[0])
        for key in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[key] += w[i][key]
            w_avg[key] = torch.div(w_avg[key], len(w))
        return w_avg