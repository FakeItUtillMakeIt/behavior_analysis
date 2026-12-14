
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

