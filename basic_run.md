docker run -d --name behavior_analysis_v2.3 -v /etc/localtime:/etc/localtime:ro  --restart always -p 10233:10233 behavior_analysis:2.3 /bin/bash /root/start.sh

# 安全视频分析接口冒烟（本地）
# 1) 启动服务
#    cd detect && python app.py        # 监听 0.0.0.0:10235

# 2) 添加任务（4000 端口示例回调服务见 test/test_server.py）
curl -s -X POST localhost:10235/AI/video/security/addUrl -H 'Content-Type: application/json' \
  -d '[{"id":"t1","streamUrl":"/app/panpa_test.mp4","algorithmCode":0,"objectClassId":[0,1,2],"polPoints":[],"callBackUrl":"http://127.0.0.1:5000/api/behavior_analysis/v1/result"}]'

# 3) 查询 / 停止
curl -s localhost:10235/AI/video/security/queryUrl
curl -s -X POST localhost:10235/AI/video/security/stopUrl -H 'Content-Type: application/json' -d '[{"id":"t1"}]'

# 期望：addUrl 返回 success:true；queryUrl 出现 t1；回调服务收到含 oriImg/resultImg/statusCode 的 POST；stopUrl 后 queryUrl 为空。
