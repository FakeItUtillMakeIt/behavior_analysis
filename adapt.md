
添加视频流:
    Post请求：http://IP:PORT/AI/video/security/addUrl
    请求参数：[{
        "id": "ID",//请求id，每个请求id唯一，表示这一次请求，后续停止也是以id为目标停止
        "streamUrl"："STREAM_URL",//流地址/本地视频文件地址
        "doPushStream": false,//是否推送流，true为推送，false为不推送，默认为false
        "pushStreamUrl": "PUSH_STREAM_URL",//推送的流地址
        "algorithmCode": code, //算法代码，int32 类型，0：人体行为，5：氯碱场景（烟火场景），6：水迹水汽检测，7：关系（暂不支持）
        "polPoints":[],//用于选择检测哪个区域，不填则检测视频中全部区域，填的话只检测目标区域；
        "objectClassId":[],//检测类别,当algorithmCode=0时，0表示人员入侵，1表示聚集，2表示未带安全帽，3表示未穿工作服，4表示睡岗，5表示离岗，6表示攀爬，9表示打电话，10表示抽烟，13表示摔倒，14表示未戴安全带；当algorithmCode=5时，0表示结晶检测，1表示火焰检测，2表示烟雾检测，3表示软管断流；当algorithmCode=6时，0表示水迹检测，1表示水汽检测；
        "isHwStream": false,//是否硬件加速，默认填入false
        "commonParam":{},//这是一个自定义透传参数对象，可以在其中添加任何需要随结果一起返回的自定义字段，AI服务会将这个对象原封不动地包含在回调数据中传回
        "callBackUrl": "CALL_BACK_URL"//这是AI分析服务检测到事件后推送结果的API地址，当算法检测到符合条件的事件（如安全帽检测、入侵等）时，会向这个URL发送POST请求
    }]
    响应:
    {
        "message": "请求成功",
        "resultData": [
            {"id": "ID"
            "idMessage": "Pipeline初始化成功!pipe增加成功",
            "success": true}
        ],
        "statusCode": //0为异常，1为正常
    }
回调参数:
    {
        "commonParam": {},
        "id": "ID",
        "oriImg": "",//base64编码的图片数据
        "resultImg": "",//base64编码的图片数据
        statusCode: int32,//告警码，见下方告警码
        "timestamp": 0,
    }
停止视频流：
    请求：http://IP:PORT/AI/video/security/stopUrl
    请求参数:[{"id": "ID"}]
    响应:
    {
        "message": "",
        "resultData": [
            {"id": "ID"
            "idMessage": "当前pipe正在运行,取消成功",
            "success": true}
        ],
        "statusCode": 1
    }
心跳：
    请求:http://IP:PORT/AI/video/security/heart
    请求参数：无
    响应:
    {
        "message": "请求成功",
        "statusCode": 1
    }
查询视频分析任务：
    请求:http://IP:PORT/AI/video/security/queryUrl
    请求参数：无
    响应:
    {
        "msg": "请求成功",
        "resultData": [
            {
                "algorithmCode": [],//对于启动的任务
                "fps": 0,
                "id": "ID",
                "isPushStream": false,
                "liveMilliseconds": 0,
                "msg":"正在运行",
                "pushStreamUrl": "",
                "recognitionRegion": [],
                "startTimestamp": 0,
                "state": 1,
                "streamUrl":"STREAM_URL",
            }
        ],
        "statusCode": 1
    }
查询算法配置文件:
    请求:http://IP:PORT/AI/video/security/queryConfig
    请求参数：无
    响应:
    {
        "message": "请求成功",
        "resultData": {
            "alarm_tiem_interval": 10,
            "infermodel_skip_frame": 0,
            "is_debug_mode": true,
            "pipeConcurrency": 16,
            "pull_skip_frame": 0,
            "pushFrameH": 1080,
            "pushFrameW": 1920,
            "threshold_alarm_framenumber": 10,
            "threshold_alarm_rate": 0.10000000149011612
        },
        "statusCode": 1
    }
修改算法配置文件:
    请求:http://IP:PORT/AI/video/security/modifyConfig
    请求参数：{
        "alarm_tiem_interval": 10,
        "area_threshold": 10000,
        "infermodel_skip_frame": 0,
        "is_area_filtering": true,
        "is_debug_mode": true,
        "pipeConcurrency": 4,
        "pull_skip_frame": 0,
        "pushFrameH": 1080,
        "pushFrameW": 1920,
        "threshold_alarm_framenumber": 10,
        "threshold_alarm_rate": 0.3
    }
    响应:
    {
        "message": "请求成功",
        "statusCode": 1
    }
告警码：
    0:异常
    人体行为：
        39:未穿工作服
        40:未戴安全帽
        41:电话
        42:抽烟
        45:摔倒
        52:未戴安全带
        101:聚集
        102:睡岗
        103:入侵
        104:离岗
        105:攀爬
    氯碱场景：
        57:结晶
        54:火焰
        55:烟雾
        56:软管断流
    水迹水汽检测：
        180:水迹
        181:水汽


单图检测（扩展）：
    说明：addUrl 支持直接送一张图片做检测，不需要视频流。
    新增字段：
        "image": "IMAGE",//图片内容，支持两种形式：本地图片路径 / 不含 data: 前缀的 base64 字符串
    规则：
        - streamUrl 非空时优先按视频流处理，image 被忽略；
        - streamUrl 为空且 image 非空时，按单图检测处理（任务执行一次即结束）；
        - streamUrl 与 image 都为空 -> 该条 success=false，"缺少 streamUrl 或 image"；
        - image 为 base64 时必须是不带 data:image/...;base64, 前缀的裸 base64；
        - 图片内容不超过 10MB，超过则 success=false；
        - 结果仍通过 callBackUrl 异步回调（字段同视频：oriImg / resultImg / statusCode / timestamp / commonParam / id）。
    单图支持的类别：
        - algorithmCode=0：objectClassId 0(入侵)、1(聚集)、2(未戴安全帽)、3(未穿工作服)、9(打电话)、10(抽烟)、13(摔倒)、14(未戴安全带)；不支持 4(睡岗)、5(离岗)、6(攀爬)（后三者依赖多帧/视频）；显式请求不支持的类别时该条 success=false，objectClassId 留空则自动只使用单图可判定的类别；
        - algorithmCode=5：0~3 全部支持；
        - algorithmCode=6：0、1 全部支持。
    示例：
        [{
            "id": "img1",
            "streamUrl": "",
            "image": "/data/test.jpg",
            "algorithmCode": 0,
            "objectClassId": [0, 2],
            "polPoints": [],
            "callBackUrl": "http://IP:PORT/callback"
        }]
