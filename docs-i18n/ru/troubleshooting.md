---
translation_status: translated
---

# Устранение неполадок { #troubleshooting }

## Просмотр журналов GPUStack { #view-gpustack-logs }

Вы можете просмотреть журналы GPUStack с помощью следующих команд для настроек по умолчанию:

```bash
docker logs -f gpustack
```

## Включить режим отладки. { #enable-debug-mode }

Вы можете включить режим `DEBUG`, установив флаг `--debug` при запуске GPUStack:

```diff
sudo docker run -d --name gpustack \
    ...
    gpustack/gpustack \
+    --debug
    ...
```

Вы также можете включить режим отладки GPUStack во время выполнения, выполнив следующую команду внутри контейнера **server**:

```bash
gpustack reload-config --set debug=true
```

`--debug` включает подробное журналирование, но не запускает отслеживание выделения памяти Python. Для профилирования памяти задайте `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC=true` перед запуском GPUStack. По умолчанию используется `false`; настройка не зависит от `--debug` и требует перезапуска. Включайте её при исследовании использования памяти, поскольку отслеживание увеличивает нагрузку на CPU и расход памяти.

## Настройка уровня журнала. { #configure-log-level }

Конечные точки уровня журнала требуют аутентификации.

Вы можете настроить уровень журнала сервера GPUStack во время выполнения, выполнив следующую команду внутри контейнера **server**. Аутентификация с помощью ключа API администратора:

```bash
curl -X PUT http://localhost/debug/log_level \
    -H "Authorization: Bearer <YOUR_API_KEY>" \
    -d "debug"
```

То же самое относится и к работникам GPUStack. Аутентификация с помощью локального токена работника (по умолчанию `/var/lib/gpustack/worker_token`):

```bash
curl -X PUT http://localhost:10150/debug/log_level \
    -H "Authorization: Bearer $(cat /var/lib/gpustack/worker_token)" \
    -d "debug"
```

Доступные уровни журнала: `trace`, `debug`, `info`, `warning`, `error`, `critical`.

## Сбросить пароль администратора { #reset-admin-password }

Если вы забыли пароль администратора, сбросьте его, выполнив следующую команду внутри **серверного контейнера**:

```bash
gpustack reset-admin-password
```

Если вы изменили порт по умолчанию, используя `--port` при запуске GPUStack, укажите URL-адрес GPUStack, используя параметр `--server-url`. Он должен быть запущен локально на сервере и доступен через `localhost`:

```bash
gpustack reset-admin-password --server-url http://localhost:9090
```

## Помощь в диагностике обнаружения ускорителей { #assist-in-accelerators-detection-diagnosis }

После успешного развертывания GPUStack Worker, как описано в [руководстве по установке](./installation/requirements.md),
если Работнику не удается обнаружить какие-либо устройства,
, войдите в соответствующий рабочий контейнер, выполните следующую команду и сообщите о результатах в [GPUStack](https://github.com/gpustack/gpustack/issues).

```bash
time GPUSTACK_RUNTIME_LOG_LEVEL=debug GPUSTACK_RUNTIME_LOG_EXCEPTION=1 gpustack-runtime detect --format json
```

## Помощь в диагностике развертывания модели { #assist-in-model-deployment-diagnosis }

Если у вас возникли проблемы после развертывания модели, войдите в соответствующий рабочий контейнер, выполните следующую команду и сообщите о результатах в [GPUStack](https://github.com/gpustack/gpustack/issues).

```bash
gpustack-runtime inspect <model instance name>
```

## Туннельный воркер остаётся недоступным после повторной регистрации на том же адресе { #tunnel-worker-stays-unreachable-after-re-registering-on-the-same-address }

Воркер в [режиме туннельного прокси](user-guide/cluster-management.md#tunnel-mode-worker-behind-a-firewall-or-nat) после удаления и повторной регистрации на том же компьютере с тем же `--worker-ip` отображает `Not Ready` со следующим сообщением:

```text
Server cannot access the worker's health check endpoint at http://<advertise_address>:<port>/healthz.
Please verify the port requirements in the documentation
```

Пульс работает, и воркер остаётся в этом состоянии до перезапуска сервера.

Журнал сервера каждые несколько секунд показывает причину в логгере `gpustack.websocket_proxy.message_server`:

```text
[Server] Rejecting client <worker-uuid> claiming CIDRs owned by another client: <ip>/32 (owner <other-worker-uuid>)
```

Каждый адрес одновременно может обслуживаться только одним туннелем. Прежний воркер всё ещё держит заявку на `<ip>`: либо его запись была удалена, пока процесс продолжал работать, либо его туннель стал полуоткрытым (соединение за NAT оборвалось, а сервер этого не заметил) и так и не сообщил об отключении. Идентификатор `owner` — это `worker_uuid` воркера, удерживающего заявку; в кластере с несколькими серверами выполните следующий шаг на том сервере, к которому подключён этот воркер.

1. Найдите владельца по его `worker_uuid`. Если он всё ещё в списке, удалите его в интерфейсе. Удаление воркера освобождает его туннель на всех серверах и закрывает туннель его процесса, если тот ещё работает.
2. Если владельца больше нет в списке, его туннель полуоткрыт. Сервер с проверкой активности туннеля убирает его, как только туннель молчит дольше таймаута чтения; иначе перезапустите сервер.
3. Отклонённый воркер переподключится сам и станет `Ready`. Перезапускать воркер не нужно.

Отклонения по другим причинам записываются другими формулировками и означают иное:

```text
[Server] Rejecting client <worker-uuid> with invalid claims: [...]
[Server] Rejecting client <worker-uuid> claiming CIDRs outside its addresses: [...]
[Server] Rejecting client <worker-uuid>: its worker is no longer registered
```

Первые два означают, что воркер объявляет адрес или путь сокета, который не вправе обслуживать, и указывают на неверный `--worker-ip` или изменённый клиент. Третье — воркер, запись которого удалена: его процесс переподключается и получает отказ, пока не будет зарегистрирован заново.

Релизы, предшествующие этим сообщениям, записывают всё перечисленное как `Rejecting client <worker-uuid> with out-of-policy claims: [...]`, не называя владельца. В этом случае перезапустите сервер, чтобы очистить устаревшую заявку, или зарегистрируйте воркер заново с другим `--worker-ip`.

## Не удаётся сохранить настройки кластера Kubernetes { #kubernetes-cluster-settings-cannot-be-saved }

Редактирование любого поля кластера `Kubernetes` завершается ошибкой:

```text
The first k8s_options.volumeMounts entry is reserved for the gpustack data dir (/var/lib/gpustack) and is required. Send back the entry the cluster already carries, or omit k8s_options entirely to leave the stored options unchanged.
```

Первая запись `volumeMounts` кластера Kubernetes — это зарезервированный каталог данных gpustack, и каждый отправляемый `k8s_options` должен её содержать — см. [Volume Mounts](user-guide/cluster-management.md#kubernetes-cluster-options). В этом кластере такой записи нет, поэтому отправить обратно нечего: `GET /v2/clusters/<id>` либо вообще не возвращает `k8s_options`, либо возвращает его без `volumeMounts`. Форма настроек при каждом сохранении прикладывает объект `k8s_options`, поэтому любое изменение отклоняется; принимается только `PUT`, который вообще не содержит `k8s_options`.

Это затрагивает установки, в которых кластер по умолчанию был создан самим сервером как кластер Kubernetes (Helm-чарт задаёт `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES=true`) до релиза, который создаёт эту запись при инициализации. Бэкфилл, исправляющий старые кластеры, выполняется до создания кластера по умолчанию, поэтому он не видел эту строку, а будучи один раз применённым, больше не запускается — пустые параметры переживают обновления. Обслуживание не страдает: манифесты воркеров по-прежнему рендерятся с каталогом данных, а воркеры, управляемые чартом, берут тома из чарта. Заблокировано только сохранение настроек.

Исправьте сохранённую строку через API. Сначала прочитайте кластер: `PUT` заменяет `k8s_options` целиком, поэтому любые другие ключи, которые в нём есть (`namespace`, `gpuInstanceOptions`, …), нужно добавить в тело запроса, а `name` должен совпадать с текущим именем кластера.

```bash
# Read the cluster.
curl -s http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>"

# Send it back with the reserved entry in the first slot.
curl -X PUT http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>" -H "Content-Type: application/json" \
  -d '{
    "name": "<current cluster name>",
    "k8s_options": {
      "volumeMounts": [{
        "name": "gpustack-data-dir",
        "mountPath": "/var/lib/gpustack",
        "readOnly": false,
        "volumeSource": {"hostPath": {"path": "/var/lib/gpustack", "type": "DirectoryOrCreate"}}
      }]
    }
  }'
```

Проверка отклоняет *пустой* `volumeMounts`; она не требует, чтобы запись уже существовала в хранилище, поэтому этот запрос её записывает. После этого `GET` возвращает запись, форма настроек проходит проверку, и сохранение снова работает — перезапуск не нужен. Кластеры, созданные релизом, который добавляет эту запись, в таком состоянии не оказываются.
