# User Management

GPUStack has two user roles: `Admin` and `User`.

Admins can manage clusters, resources, models, users, and system settings.

Users can manage their own API keys and access the model APIs.

## Default Admin

On bootstrap, GPUStack creates a default admin user.

The initial password is saved in `<data-dir>/initial_admin_password`.

In the default setup, this file is located at `/var/lib/gpustack/initial_admin_password` inside the server container.

You can set a custom password for the default admin by using the `--bootstrap-password` flag when starting `GPUStack`.

## Password Requirements

A password set through the UI or the API must contain at least one uppercase letter, one lowercase letter, one digit, and one of the following special characters:

```
! @ # $ % ^ & * _ + .
```

Both the UI and the API require passwords to be at least 6 characters long. The UI additionally limits passwords to at most 64 characters.

## Create User

1. Navigate to the `Users` page.
2. Click the `Add User` button.
3. Fill in `Name`, `Full Name`, `Password`, and select `Role` for the user.
4. Click the `Save` button.

## Update User

1. Navigate to the `Users` page.
2. Find the user you want to edit.
3. Click the `Edit` button in the `Operations` column.
4. Update the attributes as needed.
5. Click the `Save` button.

## Request Priority

A platform admin grants a user a **request priority class** and a **policy** for how the user's own API keys may choose within it, on the `Users` page or through the API (`request_priority_class_id` and `request_priority_policy`). A class is a named place in the queue — `urgent (40)`, `elevated (20)`, `baseline (0)`, `deferred (-20)`, or one an administrator adds under **Settings > Priority Classes** — where a larger value means more urgent and 0 is the baseline. It orders the user's requests among those waiting at the same model. A new user is given the default class, `baseline` until an administrator makes another one the default under **Settings > Priority Classes**.

The policy decides what an API key of that user may run as:

| Policy | A key without a class of its own | A key may name a class |
| --- | --- | --- |
| `DECREASE_ONLY` (the default) | the user's class | at or below the user's class |
| `CEILING` | `baseline` | at or below the user's class, which is then a ceiling |
| `FIXED` | the user's class | never |

See [API Key Management](api-key-management.md#request-priority) for how the priority is resolved and where it applies.

## Deactivate User

1. Navigate to the `Users` page.
2. Find the user you want to deactivate.
3. Click the `Deactivate Account` button in the `Operations` column.

## Activate User

1. Navigate to the `Users` page.
2. Find the user you want to activate.
3. Click the `Activate Account` button in the `Operations` column.

## Delete User

1. Navigate to the `Users` page.
2. Find the user you want to delete.
3. Click the ellipsis button in the `Operations` column, then select `Delete`.
4. Confirm the deletion.

!!! note

    The admin user cannot be deactivated or deleted from the UI.
